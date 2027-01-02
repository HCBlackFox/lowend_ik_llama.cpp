// ExFold: Unified Expert Folding for Training-Free MoE Prefill-Decode Acceleration (arXiv:2608.24938)
// Self-contained calibration collector + runtime P-mode & D-mode directed scalar-projector folding.
// Implements:
//   - Directed scalar projector s*_{s->t} = (sum w_i <u_i, v_i>) / (sum w_i ||v_i||^2 + lambda)
//   - Relative scalar-Frobenius pair loss l_{s->t} in [0, 1] + loss > 0.99 safeguard
//   - Calibrated per-expert output norm vector h_e = E[||E_e(x)||_2] for P-mode & D-mode ranking
//   - P-mode: per-token Top-K -> P ranked by alpha_{i,e} * h_e, folding into token's kept set
//   - D-mode: dynamic batch expert pool B_dec (top-D by sum_i alpha_{i,e} * h_e), remapping/folding
//             excluded slots onto argmin_{t in B_dec} l_{s->t} in-place (zero extra expert weight loads!)

#include "ggml-exfold.h"
#include "ggml-moe-dio.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

static constexpr uint32_t kExfoldVersion   = 2;
static constexpr uint32_t kBasePredVersion = 1;
static constexpr int      kMaxLayers       = 128;
static constexpr int      kMaxExperts      = 512;
static constexpr int      kMaxK            = 16;
static constexpr int      kMaxEmbd         = 8192;

struct ExfoldFileHeader {
    char     magic[4];    // "EXFD"
    uint32_t version;     // 2 (includes calibrated per-expert output norm vector h[E])
    uint32_t n_layers;
    uint32_t n_expert;
    uint64_t n_tokens;
    uint32_t reserved[2];
};

struct BasePredFileHeader {
    char     magic[4];    // "BASE"
    uint32_t version;     // 1
    uint32_t n_layers;
    uint32_t n_expert;
    uint32_t n_embd;
    uint32_t rank;
    uint64_t n_tokens;
};

static inline const float * get_z_row(const struct ggml_tensor * cur_z, int t, int nt) {
    if (!cur_z || cur_z->type != GGML_TYPE_F32 || !cur_z->data) return nullptr;
    if (cur_z->ne[2] == nt && cur_z->ne[1] == 1) {
        return (const float *)((const char *)cur_z->data + (size_t)t * cur_z->nb[2]);
    }
    if (cur_z->ne[1] == nt && cur_z->ne[2] == 1) {
        return (const float *)((const char *)cur_z->data + (size_t)t * cur_z->nb[1]);
    }
    if (nt == 1 && cur_z->ne[1] == 1 && cur_z->ne[2] == 1) {
        return (const float *)cur_z->data;
    }
    return nullptr;
}

static inline int parse_blk_layer_id(const char * name) {
    if (!name) return -1;
    if (name[0] != 'b' || name[1] != 'l' || name[2] != 'k' || name[3] != '.') return -1;
    int v = 0;
    const char * p = name + 4;
    if (*p < '0' || *p > '9') return -1;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        ++p;
    }
    if (*p != '.') return -1;
    return v;
}

static inline float dot_f32_avx2(const float * a, const float * b, int n) {
    int i = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline float dot_f16_f32_avx2(const ggml_fp16_t * a, const float * b, int n) {
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a + i + 0)));
        __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a + i + 8)));
        acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a + i)));
        acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + i), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    float sum = _mm_cvtss_f32(s1);
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += ggml_fp16_to_fp32(a[i]) * b[i];
    return sum;
}

static inline void saxpy_f32_avx2(float * dst, const float * src, float alpha, int n) {
    int i = 0;
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_loadu_ps(dst + i + 0);
        __m256 d1 = _mm256_loadu_ps(dst + i + 8);
        d0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 0), d0);
        d1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 8), d1);
        _mm256_storeu_ps(dst + i + 0, d0);
        _mm256_storeu_ps(dst + i + 8, d1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 d0 = _mm256_loadu_ps(dst + i);
        d0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), d0);
        _mm256_storeu_ps(dst + i, d0);
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

// ============================================================================
// Runtime ExFold state (loaded once from GGML_EXFOLD_PATH)
// ============================================================================

struct ExfoldRuntime {
    bool     initialized = false;
    bool     active      = false;
    int      n_layers    = 0;
    int      n_expert    = 0;

    int      p_pp        = 0;     // Token-level Top-K -> P for PP (nt > 16)
    int      p_tg        = 0;     // Token-level Top-K -> P for TG (nt <= 16)
    int      d_pp        = 0;     // Batch-level expert pool cap D for PP (nt > 16)
    int      d_tg        = 0;     // Batch-level expert pool cap D for TG (2 <= nt <= 16)
    int      pp_protect  = 0;     // Protect first/last N tokens in PP microbatches (0 = full PP folding; set 16 if needed)
    int      exact_t0    = 1;     // Lock token 0's kept experts in D-mode TG
    int      d_pool_remap = 1;    // 1 = in TG (nt<=16), remap excluded onto full retained batch pool B_batch (0 extra DRAM!)
    int      renorm_drop  = 0;    // 0 = exact ExFold paper (no renorm of orthogonal drops; 1 = L2 renorm)
    int      min_layer   = 0;
    int      max_layer   = 39;    // Default 0..39 (excludes MTP layer 40 on Qwen4-35B-A3B)
    int      pp_min_layer = 0;    // Separate PP layer range (defaults to min_layer..max_layer)
    int      pp_max_layer = 39;
    int      stats       = 0;
    int      drop_only   = 0;     // Ablation switch: 1 = drop without folding (for A/B vs ExFold)
    int      base_mode   = 0;     // 1 = BASE (arXiv:2609.36222v1): w^2 * e_hat_u(z) scoring + original-denom backfill
    int      base_fill   = 1;     // 1 = BASE backfill from active set A_l, 0 = drop ablation
    float    base_decay  = 1.0f;  // Token position weight decay in BASE batch score (1.0 = exact paper Eq. 3)
    float    base_fill_thresh = 0.0f; // Min ratio p_backfill / p_dropped (0.0 = exact paper unconditional backfill)
    float    base_energy_tg   = 0.0f; // Adaptive TG energy retention floor (e.g. 0.95..0.98; 0 = fixed D_TG)
    int      base_min_m_tg    = 8;    // Minimum active pool size in adaptive TG mode
    float    base_energy_pp   = 0.0f; // Adaptive PP per-token energy retention floor (e.g. 0.90..0.97; 0 = off)
    int      base_pp_min_k    = 2;    // Minimum kept experts per token in adaptive PP mode
    int      base_pp_max_k    = 8;    // Maximum kept experts per token in adaptive PP mode
    int      base_pp_d        = 0;    // Optional batch-level unique expert pool cap for unprotected PP tokens (0 = off)
    int      base_pp_fold     = 0;    // 1 = fold BASE-PP dropped slots via ExFold s* table (when GGML_EXFOLD_PATH loaded)
    float    base_miss_penalty = 0.0f; // Residency-aware TG tie-break penalty [0..0.99] for non-resident draft experts
    float    base_miss_floor   = 0.0f; // Residency-aware TG energy share floor [0..0.50] to skip low-value missing draft experts
    std::vector<float> base_energy_pp_layers; // Optional per-layer E_PP[L] schedule (>=1 or <=0 => exact layer)
    std::vector<int>   base_pp_d_layers;      // Optional per-layer D_PP[L] pool cap schedule (0 => uncapped)
    bool     has_table   = false;
    bool     has_base_pred = false;
    int      base_n_layers = 0;
    int      base_n_expert = 0;
    int      base_n_embd   = 0;
    int      base_rank     = 0;
    uint16_t max_loss_u16 = 64879; // 0.99 * 65535
    float    max_loss_f  = 0.99f;

    // Flat storage: [layer * E * E + s * E + t], and h_norm[layer * E + e]
    std::vector<ggml_fp16_t> s_f16;
    std::vector<uint16_t>    loss_u16;
    std::vector<float>       h_norm;

    // Full BASE linear energy predictor: a_f16[layer * E * d + e * d + k], b_f32[layer * E + e]
    std::vector<ggml_fp16_t> base_a_f16;
    std::vector<float>       base_b_f32;

    // Diagnostics counters
    int64_t stat_calls      = 0;
    int64_t stat_orig_uniq  = 0;
    int64_t stat_new_uniq   = 0;
    int64_t stat_folded     = 0;
    int64_t stat_remapped   = 0;
    int64_t stat_dropped    = 0;
    int64_t stat_pp_calls     = 0;
    int64_t stat_pp_toks      = 0;
    int64_t stat_pp_prot_toks = 0;
    int64_t stat_pp_kept_k    = 0;
    int64_t stat_pp_orig_uniq = 0;
    int64_t stat_pp_new_uniq  = 0;
    int64_t stat_pp_folded    = 0;
    double  stat_sum_s      = 0.0;
    double  stat_sum_loss   = 0.0;

    void init_once() {
        if (initialized) return;
        initialized = true;

        auto get_env_i = [](const char * name, int def) -> int {
            const char * e = std::getenv(name);
            return (e && e[0] != '\0') ? std::atoi(e) : def;
        };
        auto get_env_f = [](const char * name, float def) -> float {
            const char * e = std::getenv(name);
            return (e && e[0] != '\0') ? (float)std::atof(e) : def;
        };

        p_pp         = get_env_i("GGML_EXFOLD_P_PP", 0);
        p_tg         = get_env_i("GGML_EXFOLD_P_TG", 0);
        d_pp         = get_env_i("GGML_EXFOLD_D_PP", 0);
        d_tg         = get_env_i("GGML_EXFOLD_D_TG", 0);
        pp_protect   = get_env_i("GGML_EXFOLD_PP_PROTECT", 0);
        exact_t0     = get_env_i("GGML_EXFOLD_EXACT_T0", 1);
        d_pool_remap = get_env_i("GGML_EXFOLD_D_REMAP", 1);
        renorm_drop  = get_env_i("GGML_EXFOLD_RENORM", 0);
        min_layer    = get_env_i("GGML_EXFOLD_MIN_LAYER", 0);
        max_layer    = get_env_i("GGML_EXFOLD_MAX_LAYER", 39);
        pp_min_layer = get_env_i("GGML_EXFOLD_PP_MIN_LAYER", min_layer);
        pp_max_layer = get_env_i("GGML_EXFOLD_PP_MAX_LAYER", max_layer);
        stats        = get_env_i("GGML_EXFOLD_STATS", 0);
        drop_only    = get_env_i("GGML_EXFOLD_DROP_ONLY", 0);
        base_mode    = get_env_i("GGML_EXFOLD_BASE", 0);
        base_fill    = get_env_i("GGML_EXFOLD_BASE_FILL", 1);
        base_decay   = get_env_f("GGML_EXFOLD_BASE_DECAY", 1.0f);
        base_fill_thresh = get_env_f("GGML_EXFOLD_BASE_FILL_THRESH", 0.0f);
        base_energy_tg   = get_env_f("GGML_EXFOLD_BASE_ENERGY_TG", 0.0f);
        base_min_m_tg    = get_env_i("GGML_EXFOLD_BASE_MIN_M", 8);
        base_energy_pp   = get_env_f("GGML_EXFOLD_BASE_ENERGY_PP", 0.0f);
        base_pp_min_k    = get_env_i("GGML_EXFOLD_BASE_PP_MIN_K", 2);
        base_pp_max_k    = get_env_i("GGML_EXFOLD_BASE_PP_MAX_K", 8);
        base_pp_d        = get_env_i("GGML_EXFOLD_BASE_PP_D", 0);
        base_pp_fold     = get_env_i("GGML_EXFOLD_BASE_PP_FOLD", 0);
        base_miss_penalty = get_env_f("GGML_EXFOLD_BASE_MISS_PENALTY", 0.0f);
        base_miss_floor   = get_env_f("GGML_EXFOLD_BASE_MISS_FLOOR", 0.0f);
        if (base_miss_penalty < 0.0f) base_miss_penalty = 0.0f;
        if (base_miss_penalty > 0.99f) base_miss_penalty = 0.99f;
        if (base_miss_floor < 0.0f) base_miss_floor = 0.0f;
        if (base_miss_floor > 0.50f) base_miss_floor = 0.50f;

        if (const char * ep_str = std::getenv("GGML_EXFOLD_BASE_ENERGY_PP_LAYERS")) {
            const char * p = ep_str;
            while (*p) {
                while (*p == ' ' || *p == ',' || *p == ';') ++p;
                if (!*p) break;
                char * end = nullptr;
                float v = std::strtof(p, &end);
                if (end == p) break;
                base_energy_pp_layers.push_back(v);
                p = end;
            }
        }
        if (const char * dp_str = std::getenv("GGML_EXFOLD_BASE_PP_D_LAYERS")) {
            const char * p = dp_str;
            while (*p) {
                while (*p == ' ' || *p == ',' || *p == ';') ++p;
                if (!*p) break;
                char * end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) break;
                base_pp_d_layers.push_back((int)v);
                p = end;
            }
        }

        max_loss_f   = get_env_f("GGML_EXFOLD_MAX_LOSS", 0.99f);
        if (max_loss_f < 0.0f) max_loss_f = 0.0f;
        if (max_loss_f > 1.0f) max_loss_f = 1.0f;
        max_loss_u16 = (uint16_t)std::lround(max_loss_f * 65535.0f);

        // Optional Full BASE linear energy predictor sidecar (GGML_EXFOLD_BASE_PATH)
        const char * base_path = std::getenv("GGML_EXFOLD_BASE_PATH");
        if (base_path && base_path[0] != '\0' && (d_tg > 0 || base_energy_tg > 0.0f || base_energy_pp > 0.0f || !base_energy_pp_layers.empty())) {
            FILE * bf = std::fopen(base_path, "rb");
            if (bf) {
                BasePredFileHeader bh{};
                if (std::fread(&bh, sizeof(bh), 1, bf) == 1 &&
                    std::memcmp(bh.magic, "BASE", 4) == 0 &&
                    bh.version == kBasePredVersion &&
                    bh.n_layers > 0 && bh.n_layers <= (uint32_t)kMaxLayers &&
                    bh.n_expert > 0 && bh.n_expert <= (uint32_t)kMaxExperts &&
                    bh.n_embd > 0 && bh.n_embd <= (uint32_t)kMaxEmbd) {
                    const size_t n_a = (size_t)bh.n_layers * (size_t)bh.n_expert * (size_t)bh.n_embd;
                    const size_t n_b = (size_t)bh.n_layers * (size_t)bh.n_expert;
                    base_a_f16.resize(n_a);
                    base_b_f32.resize(n_b);
                    bool bok = true;
                    const size_t ed = (size_t)bh.n_expert * (size_t)bh.n_embd;
                    for (uint32_t l = 0; l < bh.n_layers; ++l) {
                        if (std::fread(base_a_f16.data() + (size_t)l * ed, sizeof(ggml_fp16_t), ed, bf) != ed ||
                            std::fread(base_b_f32.data() + (size_t)l * bh.n_expert, sizeof(float), bh.n_expert, bf) != bh.n_expert) {
                            bok = false;
                            break;
                        }
                    }
                    if (bok) {
                        has_base_pred = true;
                        base_n_layers = (int)bh.n_layers;
                        base_n_expert = (int)bh.n_expert;
                        base_n_embd   = (int)bh.n_embd;
                        base_rank     = (int)bh.rank;
                        base_mode     = 1;
                        if (n_layers == 0) n_layers = base_n_layers;
                        if (n_expert == 0) n_expert = base_n_expert;
                        active = true;
                        fprintf(stderr,
                                "exfold[BASE-Full]: loaded '%s' v%u (%d layers x %d experts x %d embd, rank=%d, cal_tokens=%llu, %.2f MiB) | "
                                "D_TG=%d E_TG=%.3f(minM=%d,decay=%.2f,missP=%.2f,missF=%.2f) E_PP=%.3f(layers=%zu,k=%d..%d,D_PP=%d,fold=%d,prot=%d) fill=%d thresh=%.2f exact_t0=%d tgL=[%d..%d] ppL=[%d..%d]\n",
                                base_path, bh.version, base_n_layers, base_n_expert, base_n_embd, base_rank,
                                (unsigned long long)bh.n_tokens,
                                (double)(n_a * sizeof(ggml_fp16_t) + n_b * sizeof(float)) / (1024.0 * 1024.0),
                                d_tg, base_energy_tg, base_min_m_tg, base_decay, base_miss_penalty, base_miss_floor,
                                base_energy_pp, base_energy_pp_layers.size(), base_pp_min_k, base_pp_max_k,
                                base_pp_d, base_pp_fold, pp_protect,
                                base_fill, base_fill_thresh, exact_t0, min_layer, max_layer, pp_min_layer, pp_max_layer);
                    } else {
                        base_a_f16.clear();
                        base_b_f32.clear();
                        fprintf(stderr, "exfold[BASE-Full]: truncated predictor file '%s'\n", base_path);
                    }
                } else {
                    fprintf(stderr, "exfold[BASE-Full]: invalid header in '%s'\n", base_path);
                }
                std::fclose(bf);
            } else {
                fprintf(stderr, "exfold[BASE-Full]: failed to open '%s'\n", base_path);
            }
        }

        if (p_pp <= 0 && p_tg <= 0 && d_pp <= 0 && d_tg <= 0 && !has_base_pred) {
            active = false;
            return;
        }

        const char * path = std::getenv("GGML_EXFOLD_PATH");
        if (!path || path[0] == '\0') {
            if (has_base_pred) {
                return;
            }
            if (base_mode > 0 && d_tg > 0) {
                // Table-free BASE-Lite (squared router weights + backfill, h_e = 1.0)
                has_table = false;
                n_layers  = kMaxLayers;
                n_expert  = 0;
                active    = true;
                fprintf(stderr,
                        "exfold[BASE-Lite]: table-free squared-weight mode | D_TG=%d fill=%d exact_t0=%d decay=%.2f layers=[%d..%d]\n",
                        d_tg, base_fill, exact_t0, base_decay, min_layer, max_layer);
                return;
            }
            active = false;
            return;
        }

        FILE * f = std::fopen(path, "rb");
        if (!f) {
            fprintf(stderr, "exfold: failed to open table '%s' — ExFold disabled\n", path);
            active = false;
            return;
        }
        ExfoldFileHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
            std::memcmp(hdr.magic, "EXFD", 4) != 0 ||
            (hdr.version != 1 && hdr.version != kExfoldVersion) ||
            hdr.n_layers == 0 || hdr.n_layers > (uint32_t)kMaxLayers ||
            hdr.n_expert == 0 || hdr.n_expert > (uint32_t)kMaxExperts) {
            fprintf(stderr, "exfold: invalid header in '%s' — ExFold disabled\n", path);
            std::fclose(f);
            active = false;
            return;
        }

        n_layers = (int)hdr.n_layers;
        n_expert = (int)hdr.n_expert;
        const size_t EE = (size_t)n_expert * (size_t)n_expert;
        s_f16.resize((size_t)n_layers * EE);
        loss_u16.resize((size_t)n_layers * EE);
        h_norm.assign((size_t)n_layers * (size_t)n_expert, 1.0f);

        bool ok = true;
        for (int l = 0; l < n_layers; ++l) {
            if (std::fread(s_f16.data() + l * EE, sizeof(ggml_fp16_t), EE, f) != EE ||
                std::fread(loss_u16.data() + l * EE, sizeof(uint16_t), EE, f) != EE) {
                ok = false;
                break;
            }
            if (hdr.version >= 2) {
                if (std::fread(h_norm.data() + (size_t)l * n_expert, sizeof(float), (size_t)n_expert, f) != (size_t)n_expert) {
                    ok = false;
                    break;
                }
            }
        }
        std::fclose(f);
        if (!ok) {
            fprintf(stderr, "exfold: truncated table '%s' — ExFold disabled\n", path);
            s_f16.clear();
            loss_u16.clear();
            h_norm.clear();
            active = false;
            return;
        }

        has_table = true;
        active = true;
        fprintf(stderr,
                "exfold: loaded '%s' v%u (%d layers x %d experts, cal_tokens=%llu) | "
                "P_PP=%d P_TG=%d D_PP=%d D_TG=%d exact_t0=%d d_remap=%d renorm=%d pp_prot=%d max_loss=%.3f layers=[%d..%d]%s%s\n",
                path, hdr.version, n_layers, n_expert, (unsigned long long)hdr.n_tokens,
                p_pp, p_tg, d_pp, d_tg, exact_t0, d_pool_remap, renorm_drop, pp_protect, max_loss_f, min_layer, max_layer,
                drop_only ? " [DROP_ONLY ABLATION]" : "",
                base_mode ? " [BASE-Lite TG]" : "");
    }
};

static ExfoldRuntime g_rt;
static std::once_flag g_rt_once;

static inline ExfoldRuntime & get_rt() {
    std::call_once(g_rt_once, []() { g_rt.init_once(); });
    return g_rt;
}

// ============================================================================
// Calibration Collector (active only when GGML_EXFOLD_CAL_OUT is set)
// ============================================================================

struct ExfoldCalLayer {
    std::mutex            mtx;
    bool                  allocated = false;
    std::vector<double>   C;        // sum w_s^2 * <u, v>
    std::vector<double>   U;        // sum w_s^2 * ||u||^2
    std::vector<double>   V;        // sum w_s^2 * ||v||^2
    std::vector<uint32_t> cnt;      // co-activation count
    std::vector<double>   norm_sum; // sum ||E_e(x)||_2
    std::vector<uint64_t> norm_cnt; // count of activations per expert
};

struct ExfoldCalibrator {
    bool        initialized = false;
    bool        active      = false;
    std::string out_path;
    int         max_layer   = 39;
    int         min_cnt     = 3;
    int         n_expert    = 0;
    int         n_layers    = 0;
    std::atomic<uint64_t> n_tokens_layer0{0};
    std::mutex  alloc_mtx;
    ExfoldCalLayer layers[kMaxLayers];

    void init_once() {
        if (initialized) return;
        initialized = true;
        const char * out = std::getenv("GGML_EXFOLD_CAL_OUT");
        if (!out || out[0] == '\0') {
            active = false;
            return;
        }
        out_path = out;
        const char * ml = std::getenv("GGML_EXFOLD_CAL_MAX_LAYER");
        if (ml && ml[0] != '\0') max_layer = std::atoi(ml);
        const char * mc = std::getenv("GGML_EXFOLD_CAL_MIN_CNT");
        if (mc && mc[0] != '\0') min_cnt = std::max(1, std::atoi(mc));
        active = true;
        std::atexit([]() { save_atexit(); });
        fprintf(stderr, "exfold-cal: recording expert Gram stats + output norms -> '%s' (layers 0..%d, min_cnt=%d)\n",
                out_path.c_str(), max_layer, min_cnt);
    }

    static void save_atexit();
};

static ExfoldCalibrator g_cal;
static std::once_flag   g_cal_once;

static inline ExfoldCalibrator & get_cal() {
    std::call_once(g_cal_once, []() { g_cal.init_once(); });
    return g_cal;
}

void ExfoldCalibrator::save_atexit() {
    if (!g_cal.active || g_cal.n_layers <= 0 || g_cal.n_expert <= 0) return;

    const int L = g_cal.n_layers;
    const int E = g_cal.n_expert;
    const size_t EE = (size_t)E * (size_t)E;

    FILE * f = std::fopen(g_cal.out_path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "exfold-cal: ERROR failed to open '%s' for writing!\n", g_cal.out_path.c_str());
        return;
    }

    ExfoldFileHeader hdr{};
    std::memcpy(hdr.magic, "EXFD", 4);
    hdr.version  = kExfoldVersion;
    hdr.n_layers = (uint32_t)L;
    hdr.n_expert = (uint32_t)E;
    hdr.n_tokens = g_cal.n_tokens_layer0.load(std::memory_order_relaxed);
    std::fwrite(&hdr, sizeof(hdr), 1, f);

    std::vector<ggml_fp16_t> s_buf(EE);
    std::vector<uint16_t>    l_buf(EE);
    std::vector<float>       h_buf((size_t)E);

    int64_t total_valid_pairs = 0;
    int64_t total_good_pairs  = 0;
    double  sum_good_loss     = 0.0;
    double  sum_good_s        = 0.0;
    double  sum_best_loss_all = 0.0;
    int64_t cnt_best_loss_all = 0;

    for (int l = 0; l < L; ++l) {
        std::fill(s_buf.begin(), s_buf.end(), ggml_fp32_to_fp16(0.0f));
        std::fill(l_buf.begin(), l_buf.end(), (uint16_t)65535);
        std::fill(h_buf.begin(), h_buf.end(), 1.0f);

        ExfoldCalLayer & cl = g_cal.layers[l];
        if (cl.allocated) {
            // Compute calibrated average output norm h_e = E[||E_e(x)||_2]
            double layer_h_sum = 0.0;
            int    layer_h_cnt = 0;
            for (int e = 0; e < E; ++e) {
                if (cl.norm_cnt[e] > 0) {
                    double avg_n = cl.norm_sum[e] / (double)cl.norm_cnt[e];
                    h_buf[e] = (float)avg_n;
                    layer_h_sum += avg_n;
                    ++layer_h_cnt;
                }
            }
            const float fallback_h = (layer_h_cnt > 0) ? (float)(layer_h_sum / layer_h_cnt) : 1.0f;
            for (int e = 0; e < E; ++e) {
                if (cl.norm_cnt[e] == 0) h_buf[e] = fallback_h;
            }

            // Scale-aware ridge lambda = 1e-3 * avg_V (matches ExFold paper)
            double sum_V = 0.0;
            int64_t n_V  = 0;
            for (size_t idx = 0; idx < EE; ++idx) {
                if (cl.cnt[idx] >= (uint32_t)g_cal.min_cnt && cl.V[idx] > 0.0) {
                    sum_V += cl.V[idx];
                    ++n_V;
                }
            }
            const double lambda = (n_V > 0) ? (1e-3 * (sum_V / (double)n_V)) : 1e-5;

            for (int s = 0; s < E; ++s) {
                double best_s_loss = 1.0;
                for (int t = 0; t < E; ++t) {
                    const size_t idx = (size_t)s * E + t;
                    if (s == t) {
                        s_buf[idx] = ggml_fp32_to_fp16(1.0f);
                        l_buf[idx] = 0;
                        continue;
                    }
                    const uint32_t c_obs = cl.cnt[idx];
                    if (c_obs < (uint32_t)g_cal.min_cnt) continue;
                    const double u_val = cl.U[idx];
                    const double v_val = cl.V[idx];
                    const double c_val = cl.C[idx];
                    if (u_val <= 1e-12 || v_val <= 1e-12) continue;

                    ++total_valid_pairs;
                    const double shrink = (double)c_obs / ((double)c_obs + 2.0);
                    double s_star = shrink * (c_val / (v_val + lambda));
                    if (!std::isfinite(s_star)) continue;
                    if (s_star >  4.0) s_star =  4.0;
                    if (s_star < -4.0) s_star = -4.0;

                    double loss = (u_val - 2.0 * s_star * c_val + s_star * s_star * v_val) / u_val;
                    if (!std::isfinite(loss) || loss < 0.0) loss = 0.0;
                    if (loss > 1.0) loss = 1.0;

                    if (loss < best_s_loss) best_s_loss = loss;
                    if (loss <= 0.99) {
                        ++total_good_pairs;
                        sum_good_loss += loss;
                        sum_good_s    += s_star;
                    }
                    s_buf[idx] = ggml_fp32_to_fp16((float)s_star);
                    l_buf[idx] = (uint16_t)std::lround(loss * 65535.0);
                }
                if (best_s_loss < 1.0) {
                    sum_best_loss_all += best_s_loss;
                    ++cnt_best_loss_all;
                }
            }
        }

        std::fwrite(s_buf.data(), sizeof(ggml_fp16_t), EE, f);
        std::fwrite(l_buf.data(), sizeof(uint16_t), EE, f);
        std::fwrite(h_buf.data(), sizeof(float), (size_t)E, f);
    }

    std::fclose(f);
    const double total_offdiag = (double)L * (double)E * (double)(E - 1);
    fprintf(stderr,
            "exfold-cal: saved '%s' v%u (%d layers x %d experts, tokens=%llu, size=%.2f MiB)\n"
            "  valid pairs (cnt>=%d): %lld / %.0f (%.1f%%) | good pairs (loss<=0.99): %lld (%.1f%% of valid)\n"
            "  avg good loss: %.4f | avg best-target loss/expert: %.4f | avg good s*: %.4f\n",
            g_cal.out_path.c_str(), kExfoldVersion, L, E, (unsigned long long)hdr.n_tokens,
            (double)(sizeof(hdr) + L * (EE * 4 + (size_t)E * sizeof(float))) / (1024.0 * 1024.0),
            g_cal.min_cnt, (long long)total_valid_pairs, total_offdiag,
            100.0 * (double)total_valid_pairs / (total_offdiag > 0 ? total_offdiag : 1.0),
            (long long)total_good_pairs,
            100.0 * (double)total_good_pairs / (total_valid_pairs > 0 ? (double)total_valid_pairs : 1.0),
            total_good_pairs > 0 ? (sum_good_loss / total_good_pairs) : 1.0,
            cnt_best_loss_all > 0 ? (sum_best_loss_all / cnt_best_loss_all) : 1.0,
            total_good_pairs > 0 ? (sum_good_s / total_good_pairs) : 0.0);
}

} // namespace

extern "C" {

static int g_ggml_exfold_active      = -1;
static int g_ggml_exfold_cal_active  = -1;
static int g_ggml_exfold_base_active = -1;

static constexpr int kBaseMaxNt = 16;
static int   g_base_probs_E  = 0;
static int   g_base_probs_nt = 0;
static float g_base_probs[kBaseMaxNt * kMaxExperts];

static constexpr int kPpMaskMaxNt = 4096;
static bool    g_pp_mask_active = false;
static int     g_pp_mask_nt     = 0;
static uint8_t g_pp_mask[kPpMaskMaxNt];

void ggml_exfold_set_pp_mask(const uint8_t * prot_mask, int nt) {
    if (!prot_mask || nt <= 0 || nt > kPpMaskMaxNt) {
        g_pp_mask_active = false;
        g_pp_mask_nt     = 0;
        return;
    }
    std::memcpy(g_pp_mask, prot_mask, (size_t)nt);
    g_pp_mask_nt     = nt;
    g_pp_mask_active = true;
}

int ggml_exfold_is_enabled(void) {
    int v = g_ggml_exfold_active;
    if (v < 0) {
        v = get_rt().active ? 1 : 0;
        g_ggml_exfold_active = v;
    }
    return v;
}

int ggml_exfold_cal_enabled(void) {
    int v = g_ggml_exfold_cal_active;
    if (v < 0) {
        v = get_cal().active ? 1 : 0;
        g_ggml_exfold_cal_active = v;
    }
    return v;
}

int ggml_exfold_base_enabled(void) {
    int v = g_ggml_exfold_base_active;
    if (v < 0) {
        const ExfoldRuntime & rt = get_rt();
        v = (rt.active && rt.base_mode > 0 && (rt.d_tg > 0 || rt.base_energy_tg > 0.0f)) ? 1 : 0;
        g_ggml_exfold_base_active = v;
    }
    return v;
}

void ggml_exfold_capture_probs(const struct ggml_tensor * probs) {
    if (!probs || probs->type != GGML_TYPE_F32 || !probs->data) return;
    const int E  = (int)probs->ne[0];
    const int nt = (int)probs->ne[1];
    if (E <= 1 || E > kMaxExperts || nt < 2 || nt > kBaseMaxNt) {
        g_base_probs_E  = 0;
        g_base_probs_nt = 0;
        return;
    }
    for (int t = 0; t < nt; ++t) {
        const float * row = (const float *)((const char *)probs->data + (size_t)t * probs->nb[1]);
        std::memcpy(g_base_probs + (size_t)t * (size_t)E, row, (size_t)E * sizeof(float));
    }
    g_base_probs_E  = E;
    g_base_probs_nt = nt;
}

void ggml_exfold_capture_logits(const struct ggml_tensor * logits) {
    if (!logits || logits->type != GGML_TYPE_F32 || !logits->data) return;
    const int E  = (int)logits->ne[0];
    const int nt = (int)logits->ne[1];
    if (E <= 1 || E > kMaxExperts || nt < 2 || nt > kBaseMaxNt) {
        g_base_probs_E  = 0;
        g_base_probs_nt = 0;
        return;
    }
    for (int t = 0; t < nt; ++t) {
        const float * row = (const float *)((const char *)logits->data + (size_t)t * logits->nb[1]);
        float max_l = row[0];
        for (int e = 1; e < E; ++e) {
            if (row[e] > max_l) max_l = row[e];
        }
        float * dst = g_base_probs + (size_t)t * (size_t)E;
        for (int e = 0; e < E; ++e) {
            dst[e] = std::exp(row[e] - max_l);
        }
    }
    g_base_probs_E  = E;
    g_base_probs_nt = nt;
}

void ggml_exfold_apply(const struct ggml_tensor * up_exps,
                       const struct ggml_tensor * cur_z,
                       struct ggml_tensor       * ids,
                       struct ggml_tensor       * weights) {
    ExfoldRuntime & rt = get_rt();
    if (!rt.active || !up_exps || !ids || !weights) return;

    const int E = (int)up_exps->ne[2];
    if (E <= 1 || E > kMaxExperts) return;
    if (rt.has_table && E != rt.n_expert) return;

    if (ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32) return;
    const int K  = (int)ids->ne[0];
    const int nt = (int)ids->ne[1];
    if (K <= 1 || K > kMaxK || nt <= 0) return;
    if (weights->ne[0] != 1 || weights->ne[1] != K || weights->ne[2] != nt) return;

    const bool is_pp = (nt > 16);
    const int layer_id = parse_blk_layer_id(up_exps->name);
    const bool has_pp_layer_vec = (is_pp && !rt.base_energy_pp_layers.empty());
    const int lmin = is_pp ? (has_pp_layer_vec ? 0 : rt.pp_min_layer) : rt.min_layer;
    const int lmax = is_pp ? (has_pp_layer_vec ? (rt.n_layers - 1) : rt.pp_max_layer) : rt.max_layer;
    if (layer_id < lmin || layer_id > lmax || layer_id >= rt.n_layers) return;

    const bool use_pp_mask = (is_pp && g_pp_mask_active && g_pp_mask_nt == nt);

    // ========================================================================
    // Adaptive Energy-Floor BASE-PP path: per-token predicted removal energy
    //   + Per-layer adaptive E_PP[L] / D_PP[L] schedule (BASE v2)
    //   + Absolute Head/Tail/Control protection (arXiv:2610.22454)
    //   + Optional batch expert pool cap D_PP (protects RAM/NVMe on 16 GB)
    //   + Optional ExFold directed scalar folding on dropped slots
    // ========================================================================
    const float e_thresh_pp = (has_pp_layer_vec && layer_id < (int)rt.base_energy_pp_layers.size())
                              ? rt.base_energy_pp_layers[layer_id]
                              : rt.base_energy_pp;
    if (is_pp && has_pp_layer_vec && (e_thresh_pp <= 0.0f || e_thresh_pp >= 0.9999f)) return;
    if (is_pp && rt.has_base_pred && e_thresh_pp > 0.0f && e_thresh_pp < 0.9999f &&
        cur_z && cur_z->type == GGML_TYPE_F32 && (int)cur_z->ne[0] == rt.base_n_embd &&
        layer_id < rt.base_n_layers && E == rt.base_n_expert) {
        const int d = rt.base_n_embd;
        const ggml_fp16_t * a_layer = rt.base_a_f16.data() + (size_t)layer_id * (size_t)E * (size_t)d;
        const float       * b_layer = rt.base_b_f32.data() + (size_t)layer_id * (size_t)E;
        const int prot  = (rt.pp_protect > 0) ? rt.pp_protect : 0;
        const int min_k = std::max(1, std::min(K, rt.base_pp_min_k));
        const int max_k = std::max(min_k, std::min(K, rt.base_pp_max_k));
        const float e_thresh = e_thresh_pp;
        const int raw_d_cap = (layer_id < (int)rt.base_pp_d_layers.size()) ? rt.base_pp_d_layers[layer_id] : rt.base_pp_d;
        const int d_cap = (raw_d_cap > 0 && raw_d_cap < E) ? raw_d_cap : 0;
        const bool do_fold = (rt.base_pp_fold > 0 && rt.has_table && layer_id < rt.n_layers && E == rt.n_expert);
        const ggml_fp16_t * s_mat = do_fold ? (rt.s_f16.data()    + (size_t)layer_id * (size_t)E * (size_t)E) : nullptr;
        const uint16_t    * l_mat = do_fold ? (rt.loss_u16.data() + (size_t)layer_id * (size_t)E * (size_t)E) : nullptr;

        static thread_local std::vector<int32_t> tl_ids;
        static thread_local std::vector<float>   tl_w;
        static thread_local std::vector<float>   tl_en;
        static thread_local std::vector<uint8_t> tl_kept;
        static thread_local std::vector<uint8_t> tl_prot;
        const size_t n_slots = (size_t)nt * (size_t)K;
        if (tl_ids.size() < n_slots) {
            tl_ids.resize(n_slots);
            tl_w.resize(n_slots);
            tl_en.resize(n_slots);
            tl_kept.resize(n_slots);
        }
        if (tl_prot.size() < (size_t)nt) tl_prot.resize((size_t)nt);

        uint8_t orig_uniq[kMaxExperts];
        uint8_t kept_uniq[kMaxExperts];
        uint8_t locked_exp[kMaxExperts];
        float   pool_en[kMaxExperts];
        std::memset(orig_uniq,  0, (size_t)E);
        std::memset(kept_uniq,  0, (size_t)E);
        std::memset(locked_exp, 0, (size_t)E);
        std::memset(pool_en,    0, (size_t)E * sizeof(float));

        float z_bar[kMaxEmbd];
        int n_orig_uniq = 0;
        int n_kept_uniq = 0;
        int64_t prot_toks = 0;

        // Step 1: Per-token protection + PCA-128 adaptive energy selection
        for (int t = 0; t < nt; ++t) {
            const char * id_row = (const char *)ids->data + (size_t)t * ids->nb[1];
            const char * w_row  = (const char *)weights->data + (size_t)t * weights->nb[2];
            const bool is_prot = use_pp_mask
                ? (g_pp_mask[t] != 0)
                : (prot > 0 && (nt <= 2 * prot || t < prot || t >= nt - prot));
            tl_prot[t] = is_prot ? 1 : 0;

            int n_val = 0;
            for (int j = 0; j < K; ++j) {
                const int32_t e = *(const int32_t *)(id_row + (size_t)j * ids->nb[0]);
                const float   w = *(const float   *)(w_row  + (size_t)j * weights->nb[1]);
                tl_ids[t * K + j]  = e;
                tl_w[t * K + j]    = w;
                tl_en[t * K + j]   = -1.0f;
                tl_kept[t * K + j] = 0;
                if (e >= 0 && e < E && w > 0.0f) {
                    ++n_val;
                    if (!orig_uniq[e]) { orig_uniq[e] = 1; ++n_orig_uniq; }
                }
            }

            if (is_prot) {
                ++prot_toks;
                for (int j = 0; j < K; ++j) {
                    const int32_t e = tl_ids[t * K + j];
                    if (e >= 0 && e < E && tl_w[t * K + j] > 0.0f) {
                        tl_kept[t * K + j] = 1;
                        locked_exp[e] = 1;
                        if (!kept_uniq[e]) { kept_uniq[e] = 1; ++n_kept_uniq; }
                    }
                }
                continue;
            }

            const float * z_row = get_z_row(cur_z, t, nt);
            if (!z_row || n_val <= min_k) {
                for (int j = 0; j < K; ++j) {
                    const int32_t e = tl_ids[t * K + j];
                    if (e >= 0 && e < E && tl_w[t * K + j] > 0.0f) {
                        tl_kept[t * K + j] = 1;
                        if (!kept_uniq[e]) { kept_uniq[e] = 1; ++n_kept_uniq; }
                    }
                }
                continue;
            }

            const float nrm2 = dot_f32_avx2(z_row, z_row, d);
            const float inv  = 1.0f / std::sqrt(nrm2 + 1e-12f);
            for (int k = 0; k < d; ++k) z_bar[k] = z_row[k] * inv;

            int   order[kMaxK];
            int   n_ord = 0;
            float tot_e = 0.0f;
            for (int j = 0; j < K; ++j) {
                const int32_t e = tl_ids[t * K + j];
                const float   w = tl_w[t * K + j];
                if (e >= 0 && e < E && w > 0.0f) {
                    float s_hat = b_layer[e] + dot_f16_f32_avx2(a_layer + (size_t)e * (size_t)d, z_bar, d);
                    if (s_hat >  20.0f) s_hat =  20.0f;
                    if (s_hat < -20.0f) s_hat = -20.0f;
                    const float ej = (w * w) * std::exp(s_hat);
                    tl_en[t * K + j] = ej;
                    tot_e += ej;
                    order[n_ord++] = j;
                }
            }

            if (n_ord <= min_k || tot_e <= 1e-20f) {
                for (int a = 0; a < n_ord; ++a) {
                    const int slot = order[a];
                    const int32_t e = tl_ids[t * K + slot];
                    tl_kept[t * K + slot] = 1;
                    if (!kept_uniq[e]) { kept_uniq[e] = 1; ++n_kept_uniq; }
                }
                continue;
            }

            for (int a = 1; a < n_ord; ++a) {
                const int key = order[a];
                const float kv = tl_en[t * K + key];
                int b = a - 1;
                while (b >= 0 && tl_en[t * K + order[b]] < kv) {
                    order[b + 1] = order[b];
                    --b;
                }
                order[b + 1] = key;
            }

            const float target_e = e_thresh * tot_e;
            float acc_e = 0.0f;
            int k_keep = 0;
            while (k_keep < n_ord && k_keep < max_k) {
                const int slot = order[k_keep];
                const int32_t e = tl_ids[t * K + slot];
                tl_kept[t * K + slot] = 1;
                acc_e += tl_en[t * K + slot];
                pool_en[e] += tl_en[t * K + slot];
                if (!kept_uniq[e]) { kept_uniq[e] = 1; ++n_kept_uniq; }
                ++k_keep;
                if (k_keep >= min_k && acc_e >= target_e) break;
            }
        }

        // Step 2: Optional batch expert pool cap D_PP for unprotected middle-document tokens
        if (d_cap > 0 && n_kept_uniq > d_cap) {
            uint8_t in_pool[kMaxExperts];
            std::memset(in_pool, 0, (size_t)E);
            int n_pool = 0;
            for (int e = 0; e < E; ++e) {
                if (locked_exp[e]) {
                    in_pool[e] = 1;
                    ++n_pool;
                }
            }
            if (n_pool < d_cap) {
                int cand[kMaxExperts];
                int n_cand = 0;
                for (int e = 0; e < E; ++e) {
                    if (kept_uniq[e] && !in_pool[e]) cand[n_cand++] = e;
                }
                const int need = std::min(d_cap - n_pool, n_cand);
                if (need > 0) {
                    std::partial_sort(cand, cand + need, cand + n_cand,
                        [&](int a, int b) { return pool_en[a] > pool_en[b]; });
                    for (int i = 0; i < need; ++i) {
                        in_pool[cand[i]] = 1;
                        ++n_pool;
                    }
                }
            }
            // Drop unprotected slots outside in_pool (always retain >= 1 expert per token)
            for (int t = 0; t < nt; ++t) {
                if (tl_prot[t]) continue;
                int kept_cnt = 0;
                int best_in_pool_j = -1;
                float best_in_pool_en = -1.0f;
                int best_any_j = -1;
                float best_any_en = -1.0f;
                for (int j = 0; j < K; ++j) {
                    const int32_t e = tl_ids[t * K + j];
                    if (e < 0 || e >= E || tl_w[t * K + j] <= 0.0f) continue;
                    const float ej = tl_en[t * K + j];
                    if (ej > best_any_en) { best_any_en = ej; best_any_j = j; }
                    if (in_pool[e] && ej > best_in_pool_en) { best_in_pool_en = ej; best_in_pool_j = j; }
                    if (tl_kept[t * K + j] && !in_pool[e]) {
                        tl_kept[t * K + j] = 0;
                    }
                    if (tl_kept[t * K + j]) ++kept_cnt;
                }
                if (kept_cnt == 0) {
                    const int pick = (best_in_pool_j >= 0) ? best_in_pool_j : best_any_j;
                    if (pick >= 0) {
                        tl_kept[t * K + pick] = 1;
                        in_pool[tl_ids[t * K + pick]] = 1;
                    }
                }
            }
        }

        // Step 3: Commit ids/weights + optional ExFold directed scalar folding onto token's kept set
        uint8_t final_uniq[kMaxExperts];
        if (rt.stats) std::memset(final_uniq, 0, (size_t)E);
        int n_final_uniq = 0;
        int64_t kept_sum = 0;
        int64_t n_folded = 0;

        for (int t = 0; t < nt; ++t) {
            char * id_row = (char *)ids->data + (size_t)t * ids->nb[1];
            char * w_row  = (char *)weights->data + (size_t)t * weights->nb[2];

            if (tl_prot[t]) {
                for (int j = 0; j < K; ++j) {
                    const int32_t e = tl_ids[t * K + j];
                    if (e >= 0 && e < E && tl_w[t * K + j] > 0.0f) {
                        ++kept_sum;
                        if (rt.stats && !final_uniq[e]) { final_uniq[e] = 1; ++n_final_uniq; }
                    }
                }
                continue;
            }

            float out_w[kMaxK];
            for (int j = 0; j < K; ++j) {
                out_w[j] = tl_kept[t * K + j] ? tl_w[t * K + j] : 0.0f;
            }

            if (do_fold) {
                for (int j = 0; j < K; ++j) {
                    if (tl_kept[t * K + j]) continue;
                    const int32_t s = tl_ids[t * K + j];
                    const float ws = tl_w[t * K + j];
                    if (s < 0 || s >= E || ws <= 0.0f) continue;
                    const uint16_t * l_row = l_mat + (size_t)s * (size_t)E;
                    int best_m = -1;
                    uint16_t best_loss = 65535;
                    for (int m = 0; m < K; ++m) {
                        if (!tl_kept[t * K + m]) continue;
                        const int32_t te = tl_ids[t * K + m];
                        if (te >= 0 && te < E && l_row[te] < best_loss) {
                            best_loss = l_row[te];
                            best_m = m;
                        }
                    }
                    if (best_m >= 0 && best_loss <= rt.max_loss_u16) {
                        const int32_t te = tl_ids[t * K + best_m];
                        const float s_proj = ggml_fp16_to_fp32(s_mat[(size_t)s * (size_t)E + (size_t)te]);
                        out_w[best_m] += ws * s_proj;
                        ++n_folded;
                    }
                }
            }

            for (int j = 0; j < K; ++j) {
                if (tl_kept[t * K + j]) {
                    const int32_t e = tl_ids[t * K + j];
                    *(int32_t *)(id_row + (size_t)j * ids->nb[0])    = e;
                    *(float   *)(w_row  + (size_t)j * weights->nb[1]) = out_w[j];
                    ++kept_sum;
                    if (rt.stats && e >= 0 && e < E && !final_uniq[e]) { final_uniq[e] = 1; ++n_final_uniq; }
                } else {
                    *(int32_t *)(id_row + (size_t)j * ids->nb[0])    = -1;
                    *(float   *)(w_row  + (size_t)j * weights->nb[1]) = 0.0f;
                }
            }
        }

        if (rt.stats) {
            ++rt.stat_pp_calls;
            rt.stat_pp_toks      += nt;
            rt.stat_pp_prot_toks += prot_toks;
            rt.stat_pp_kept_k    += kept_sum;
            rt.stat_pp_orig_uniq += n_orig_uniq;
            rt.stat_pp_new_uniq  += n_final_uniq;
            rt.stat_pp_folded    += n_folded;
            if ((rt.stat_pp_calls % 200) == 0) {
                fprintf(stderr,
                        "exfold[BASE-PP]: calls=%lld toks=%lld(prot=%.1f%%) avg_k=%.2f/%d (%.1f%%) uniq=%.1f->%.1f (-%.1f%%) folded=%lld\n",
                        (long long)rt.stat_pp_calls, (long long)rt.stat_pp_toks,
                        100.0 * (double)rt.stat_pp_prot_toks / (double)rt.stat_pp_toks,
                        (double)rt.stat_pp_kept_k / (double)rt.stat_pp_toks, K,
                        100.0 * (double)rt.stat_pp_kept_k / ((double)rt.stat_pp_toks * K),
                        (double)rt.stat_pp_orig_uniq / rt.stat_pp_calls,
                        (double)rt.stat_pp_new_uniq  / rt.stat_pp_calls,
                        100.0 * (1.0 - (double)rt.stat_pp_new_uniq / (rt.stat_pp_orig_uniq > 0 ? (double)rt.stat_pp_orig_uniq : 1.0)),
                        (long long)rt.stat_pp_folded);
            }
        }
        return;
    }

    // ========================================================================
    // BASE-TG path (arXiv:2609.36222v1): TG batched verify (2 <= nt <= 16)
    //   Supports both fixed budget (D_TG=M) AND adaptive energy floor (E_TG in (0,1))
    // ========================================================================
    const bool base_tg_adaptive = (!is_pp && rt.base_mode > 0 && nt >= 2 && rt.base_energy_tg > 0.0f);
    const bool base_tg_fixed    = (!is_pp && rt.base_mode > 0 && nt >= 2 && rt.d_tg > 0 && rt.d_tg < E);
    if (base_tg_adaptive || base_tg_fixed) {
        const int M_cap = (rt.d_tg > 0 && rt.d_tg < E) ? rt.d_tg : E;
        const int M_min = base_tg_adaptive ? std::max(K, rt.base_min_m_tg) : M_cap;

        int32_t orig_id[kBaseMaxNt][kMaxK];
        float   orig_w[kBaseMaxNt][kMaxK];
        uint8_t cur_uniq[kMaxExperts];
        std::memset(cur_uniq, 0, (size_t)E);

        int n_orig_uniq = 0;
        for (int t = 0; t < nt; ++t) {
            const char * id_row = (const char *)ids->data + (size_t)t * ids->nb[1];
            const char * w_row  = (const char *)weights->data + (size_t)t * weights->nb[2];
            for (int j = 0; j < K; ++j) {
                int32_t e = *(const int32_t *)(id_row + (size_t)j * ids->nb[0]);
                float   w = *(const float   *)(w_row  + (size_t)j * weights->nb[1]);
                orig_id[t][j] = e;
                orig_w[t][j]  = w;
                if (e >= 0 && e < E && !cur_uniq[e]) {
                    cur_uniq[e] = 1;
                    ++n_orig_uniq;
                }
            }
        }

        if (n_orig_uniq <= M_min) {
            if (rt.stats) {
                ++rt.stat_calls;
                rt.stat_orig_uniq += n_orig_uniq;
                rt.stat_new_uniq  += n_orig_uniq;
            }
            return; // Already within min budget: 100% exact!
        }

        uint8_t in_pool[kMaxExperts];
        int     pool_list[kMaxExperts];
        int     n_pool = 0;
        std::memset(in_pool, 0, (size_t)E);

        if (rt.exact_t0) {
            for (int j = 0; j < K && n_pool < M_cap; ++j) {
                int e = orig_id[0][j];
                if (e >= 0 && e < E && !in_pool[e]) {
                    in_pool[e] = 1;
                    pool_list[n_pool++] = e;
                }
            }
        }

        float score[kMaxExperts];
        std::memset(score, 0, (size_t)E * sizeof(float));

        const bool use_full_pred =
            (rt.has_base_pred && cur_z && cur_z->type == GGML_TYPE_F32 &&
             (int)cur_z->ne[0] == rt.base_n_embd &&
             layer_id < rt.base_n_layers && E == rt.base_n_expert);

        if (use_full_pred) {
            const int d = rt.base_n_embd;
            const ggml_fp16_t * a_layer = rt.base_a_f16.data() + (size_t)layer_id * (size_t)E * (size_t)d;
            const float       * b_layer = rt.base_b_f32.data() + (size_t)layer_id * (size_t)E;
            float z_bar[kMaxEmbd];
            float decay = 1.0f;
            for (int t = 0; t < nt; ++t) {
                const float * z_row = get_z_row(cur_z, t, nt);
                bool has_z = false;
                if (z_row) {
                    const float nrm2 = dot_f32_avx2(z_row, z_row, d);
                    const float inv  = 1.0f / std::sqrt(nrm2 + 1e-12f);
                    for (int k = 0; k < d; ++k) z_bar[k] = z_row[k] * inv;
                    has_z = true;
                }
                for (int j = 0; j < K; ++j) {
                    const int32_t e = orig_id[t][j];
                    if (e < 0 || e >= E) continue;
                    if (!base_tg_adaptive && in_pool[e]) continue;
                    const float w = orig_w[t][j];
                    float s_hat = b_layer[e];
                    if (has_z) {
                        s_hat += dot_f16_f32_avx2(a_layer + (size_t)e * (size_t)d, z_bar, d);
                    }
                    if (s_hat >  20.0f) s_hat =  20.0f;
                    if (s_hat < -20.0f) s_hat = -20.0f;
                    const float e_hat = std::exp(s_hat);
                    score[e] += decay * (w * w) * e_hat;
                }
                decay *= rt.base_decay;
            }
        } else {
            const float * h_vec = rt.has_table ? (rt.h_norm.data() + (size_t)layer_id * (size_t)E) : nullptr;
            float decay = 1.0f;
            for (int t = 0; t < nt; ++t) {
                for (int j = 0; j < K; ++j) {
                    const int32_t e = orig_id[t][j];
                    if (e < 0 || e >= E) continue;
                    if (!base_tg_adaptive && in_pool[e]) continue;
                    const float h = h_vec ? h_vec[e] : 1.0f;
                    const float wh = orig_w[t][j] * h;
                    score[e] += decay * (wh * wh);
                }
                decay *= rt.base_decay;
            }
        }

        int active_list[kMaxExperts];
        int n_act = 0;
        double total_energy = 0.0;
        double kept_energy  = 0.0;
        for (int e = 0; e < E; ++e) {
            if (!cur_uniq[e]) continue;
            total_energy += (double)score[e];
            if (in_pool[e]) {
                kept_energy += (double)score[e];
            } else {
                active_list[n_act++] = e;
            }
        }

        // Optional residency-aware TG policy (BASE v2):
        //   - Token 0's experts are already locked in in_pool[].
        //   - When all candidates in active_list[] are resident, behavior is 0-ULP identical to standard BASE.
        //   - When some draft-only candidates are not in the process working set:
        //       * base_miss_penalty discounts their sort priority so resident experts win close ties.
        //       * base_miss_floor skips low-contribution draft-only missing experts (< floor * total_energy).
        uint8_t act_res[kMaxExperts];
        bool any_missing = false;
        if ((rt.base_miss_penalty > 0.0f || rt.base_miss_floor > 0.0f) && n_act > 0 && up_exps->data) {
            const size_t up_bytes = (size_t)up_exps->ne[1] * up_exps->nb[1];
            ggml_moe_probe_residency(up_exps->data, up_exps->nb[2], up_bytes, active_list, n_act, act_res);
            for (int idx = 0; idx < n_act; ++idx) {
                if (!act_res[idx]) { any_missing = true; break; }
            }
        }
        uint8_t is_res_exp[kMaxExperts];
        float   eff_score[kMaxExperts];
        if (any_missing) {
            const float miss_scale = 1.0f - rt.base_miss_penalty;
            for (int idx = 0; idx < n_act; ++idx) {
                const int e = active_list[idx];
                is_res_exp[e] = act_res[idx];
                eff_score[e]  = act_res[idx] ? score[e] : (score[e] * miss_scale);
            }
        }

        if (base_tg_adaptive) {
            if (any_missing) {
                std::sort(active_list, active_list + n_act,
                    [&](int a, int b) { return eff_score[a] > eff_score[b]; });
            } else {
                std::sort(active_list, active_list + n_act,
                    [&](int a, int b) { return score[a] > score[b]; });
            }
            const double target_energy = (double)rt.base_energy_tg * total_energy;
            const double miss_min_e    = (double)rt.base_miss_floor * total_energy;
            for (int idx = 0; idx < n_act && n_pool < M_cap; ++idx) {
                if (n_pool >= M_min && kept_energy >= target_energy) break;
                int e = active_list[idx];
                if (any_missing && !is_res_exp[e] && rt.base_miss_floor > 0.0f &&
                    n_pool >= M_min && (double)score[e] < miss_min_e) {
                    continue;
                }
                in_pool[e] = 1;
                pool_list[n_pool++] = e;
                kept_energy += (double)score[e];
            }
            if (n_pool >= n_orig_uniq) {
                if (rt.stats) {
                    ++rt.stat_calls;
                    rt.stat_orig_uniq += n_orig_uniq;
                    rt.stat_new_uniq  += n_orig_uniq;
                }
                return; // Adaptive floor kept all experts: 100% exact!
            }
        } else {
            const int need = std::min(M_cap - n_pool, n_act);
            if (need > 0) {
                if (any_missing) {
                    std::partial_sort(active_list, active_list + need, active_list + n_act,
                        [&](int a, int b) { return eff_score[a] > eff_score[b]; });
                } else {
                    std::partial_sort(active_list, active_list + need, active_list + n_act,
                        [&](int a, int b) { return score[a] > score[b]; });
                }
                for (int idx = 0; idx < need; ++idx) {
                    int e = active_list[idx];
                    in_pool[e] = 1;
                    pool_list[n_pool++] = e;
                }
            }
        }

        const bool have_probs = (rt.base_fill > 0 && g_base_probs_E == E && g_base_probs_nt == nt);
        int64_t n_bf = 0, n_dr = 0;

        for (int t = 0; t < nt; ++t) {
            char * id_row = (char *)ids->data + (size_t)t * ids->nb[1];
            char * w_row  = (char *)weights->data + (size_t)t * weights->nb[2];

            int   miss_slots[kMaxK];
            int   n_miss = 0;
            uint8_t used_tok[kMaxExperts];
            bool init_used = false;

            for (int j = 0; j < K; ++j) {
                int e = orig_id[t][j];
                if (e >= 0 && e < E && !in_pool[e]) {
                    miss_slots[n_miss++] = j;
                }
            }
            if (n_miss == 0) continue; // All K routes already in active set A_l!

            // Compute original top-K normalization denominator from captured full router probs
            bool can_backfill = false;
            float denom = 0.0f;
            const float * p_row = nullptr;
            if (have_probs) {
                p_row = g_base_probs + (size_t)t * (size_t)E;
                for (int j = 0; j < K; ++j) {
                    int e = orig_id[t][j];
                    if (e >= 0 && e < E) denom += p_row[e];
                }
                // Sanity-verify captured probs match orig_w (handles any non-softmax gating safely)
                int e0 = orig_id[t][0];
                if (denom > 1e-12f && e0 >= 0 && e0 < E &&
                    std::fabs(p_row[e0] / denom - orig_w[t][0]) < 1e-2f) {
                    can_backfill = true;
                }
            }

            if (can_backfill) {
                if (!init_used) {
                    std::memset(used_tok, 0, (size_t)E);
                    for (int j = 0; j < K; ++j) {
                        int e = orig_id[t][j];
                        if (e >= 0 && e < E && in_pool[e]) used_tok[e] = 1;
                    }
                    init_used = true;
                }
                // Rank unused experts in A_l by token t's original router probability p_row[v]
                int cand[kMaxExperts];
                int n_cand = 0;
                for (int pi = 0; pi < n_pool; ++pi) {
                    int v = pool_list[pi];
                    if (!used_tok[v]) cand[n_cand++] = v;
                }
                const int fill_n = std::min(n_miss, n_cand);
                if (fill_n > 0) {
                    std::partial_sort(cand, cand + fill_n, cand + n_cand,
                        [&](int a, int b) { return p_row[a] > p_row[b]; });
                }
                const float inv_denom = 1.0f / denom;
                for (int mi = 0; mi < n_miss; ++mi) {
                    const int slot = miss_slots[mi];
                    const int orig_e = orig_id[t][slot];
                    bool accept_bf = (mi < fill_n);
                    if (accept_bf && rt.base_fill_thresh > 0.0f && orig_e >= 0 && orig_e < E) {
                        if (p_row[cand[mi]] < rt.base_fill_thresh * p_row[orig_e]) {
                            accept_bf = false;
                        }
                    }
                    if (accept_bf) {
                        const int v = cand[mi];
                        *(int32_t *)(id_row + (size_t)slot * ids->nb[0])    = v;
                        *(float   *)(w_row  + (size_t)slot * weights->nb[1]) = p_row[v] * inv_denom;
                        ++n_bf;
                    } else {
                        *(int32_t *)(id_row + (size_t)slot * ids->nb[0])    = -1;
                        *(float   *)(w_row  + (size_t)slot * weights->nb[1]) = 0.0f;
                        ++n_dr;
                    }
                }
            } else {
                for (int mi = 0; mi < n_miss; ++mi) {
                    const int slot = miss_slots[mi];
                    *(int32_t *)(id_row + (size_t)slot * ids->nb[0])    = -1;
                    *(float   *)(w_row  + (size_t)slot * weights->nb[1]) = 0.0f;
                    ++n_dr;
                }
            }
        }

        if (rt.stats) {
            ++rt.stat_calls;
            rt.stat_orig_uniq += n_orig_uniq;
            rt.stat_new_uniq  += n_pool;
            rt.stat_remapped  += n_bf;
            rt.stat_dropped   += n_dr;
            if ((rt.stat_calls % 2000) == 0) {
                fprintf(stderr,
                        "exfold[%s]: calls=%lld uniq=%.2f->%.2f (-%.1f%%) backfill=%lld drop=%lld\n",
                        use_full_pred ? "BASE-Full" : "BASE-Lite",
                        (long long)rt.stat_calls,
                        (double)rt.stat_orig_uniq / rt.stat_calls,
                        (double)rt.stat_new_uniq  / rt.stat_calls,
                        100.0 * (1.0 - (double)rt.stat_new_uniq / (rt.stat_orig_uniq > 0 ? (double)rt.stat_orig_uniq : 1.0)),
                        (long long)rt.stat_remapped, (long long)rt.stat_dropped);
            }
        }
        return;
    }

    if (!rt.has_table) return;

    const int  P     = is_pp ? rt.p_pp : rt.p_tg;
    const int  D     = is_pp ? rt.d_pp : (nt >= 2 ? rt.d_tg : 0);
    if ((P <= 0 || P >= K) && (D <= 0 || D >= E)) return;

    const size_t EE = (size_t)E * (size_t)E;
    const ggml_fp16_t * s_mat = rt.s_f16.data() + (size_t)layer_id * EE;
    const uint16_t    * l_mat = rt.loss_u16.data() + (size_t)layer_id * EE;
    const float       * h_vec = rt.h_norm.data() + (size_t)layer_id * (size_t)E;

    static thread_local std::vector<int32_t> tl_ids;
    static thread_local std::vector<float>   tl_w;
    static thread_local std::vector<uint8_t> tl_kept;
    const size_t n_slots = (size_t)nt * (size_t)K;
    if (tl_ids.size() < n_slots) {
        tl_ids.resize(n_slots);
        tl_w.resize(n_slots);
        tl_kept.resize(n_slots);
    }

    uint8_t seen_orig[kMaxExperts];
    if (rt.stats) std::memset(seen_orig, 0, (size_t)E);
    int n_orig_uniq = 0;

    // Step 1: Load ids & weights, apply per-token P-mode ranked by alpha_{i,e} * h_e
    const int p_eff = (P > 0 && P < K) ? P : K;
    const int prot  = (is_pp && rt.pp_protect > 0) ? rt.pp_protect : 0;

    for (int t = 0; t < nt; ++t) {
        const char * id_row = (const char *)ids->data + (size_t)t * ids->nb[1];
        const char * w_row  = (const char *)weights->data + (size_t)t * weights->nb[2];
        int   order[kMaxK];
        float imp[kMaxK];
        int   n_valid = 0;
        for (int j = 0; j < K; ++j) {
            int32_t e = *(const int32_t *)(id_row + (size_t)j * ids->nb[0]);
            float   w = *(const float *)(w_row + (size_t)j * weights->nb[1]);
            tl_ids[t * K + j]  = e;
            tl_w[t * K + j]    = w;
            tl_kept[t * K + j] = 0;
            if (e >= 0 && e < E) {
                order[n_valid] = j;
                imp[j]         = w * h_vec[e];
                ++n_valid;
                if (rt.stats && !seen_orig[e]) { seen_orig[e] = 1; ++n_orig_uniq; }
            } else {
                imp[j] = -1e30f;
            }
        }
        // Protect exact Head+Tail+Control tokens (when mask active) or legacy per-ubatch ends
        const bool token_protected = use_pp_mask
            ? (g_pp_mask[t] != 0)
            : (prot > 0 && (nt <= 2 * prot || t < prot || t >= nt - prot));
        if (token_protected || p_eff >= n_valid) {
            for (int a = 0; a < n_valid; ++a) tl_kept[t * K + order[a]] = 1;
        } else {
            for (int a = 1; a < n_valid; ++a) {
                int key = order[a];
                float kv = imp[key];
                int b = a - 1;
                while (b >= 0 && imp[order[b]] < kv) {
                    order[b + 1] = order[b];
                    --b;
                }
                order[b + 1] = key;
            }
            for (int a = 0; a < p_eff; ++a) tl_kept[t * K + order[a]] = 1;
        }
    }

    // Step 2: Optional dynamic batch-level D-mode unique expert pool cap B_dec
    bool d_active = false;
    int  pool_list[kMaxExperts];
    int  n_pool = 0;
    uint8_t in_pool[kMaxExperts];

    if (D > 0 && D < E) {
        uint8_t cur_uniq[kMaxExperts];
        float   score[kMaxExperts];
        std::memset(cur_uniq, 0, (size_t)E);
        std::memset(score, 0, (size_t)E * sizeof(float));
        std::memset(in_pool, 0, (size_t)E);

        int n_cur_uniq = 0;
        float decay = 1.0f;
        for (int t = 0; t < nt; ++t) {
            for (int j = 0; j < K; ++j) {
                if (!tl_kept[t * K + j]) continue;
                int e = tl_ids[t * K + j];
                if (!cur_uniq[e]) { cur_uniq[e] = 1; ++n_cur_uniq; }
                float w = tl_w[t * K + j];
                score[e] += decay * (w > 0.0f ? w * h_vec[e] : 1e-6f);
            }
            if (!is_pp) decay *= 0.85f;
        }

        if (n_cur_uniq > D) {
            d_active = true;
            if (!is_pp && rt.exact_t0) {
                for (int j = 0; j < K && n_pool < D; ++j) {
                    if (!tl_kept[j]) continue;
                    int e = tl_ids[j];
                    if (!in_pool[e]) {
                        in_pool[e] = 1;
                        pool_list[n_pool++] = e;
                    }
                }
            }
            int active_list[kMaxExperts];
            int n_act = 0;
            for (int e = 0; e < E; ++e) {
                if (cur_uniq[e] && !in_pool[e]) active_list[n_act++] = e;
            }
            const int need = std::min(D - n_pool, n_act);
            if (need > 0) {
                std::partial_sort(active_list, active_list + need, active_list + n_act,
                    [&](int a, int b) { return score[a] > score[b]; });
                for (int idx = 0; idx < need; ++idx) {
                    int e = active_list[idx];
                    in_pool[e] = 1;
                    pool_list[n_pool++] = e;
                }
            }
            for (int t = 0; t < nt; ++t) {
                int kept_cnt = 0;
                int best_j = -1;
                float best_imp = -1e30f;
                for (int j = 0; j < K; ++j) {
                    int e = tl_ids[t * K + j];
                    if (e < 0 || e >= E) continue;
                    float iv = tl_w[t * K + j] * h_vec[e];
                    if (iv > best_imp) { best_imp = iv; best_j = j; }
                    if (tl_kept[t * K + j] && !in_pool[e]) {
                        tl_kept[t * K + j] = 0;
                    }
                    if (tl_kept[t * K + j]) ++kept_cnt;
                }
                if (kept_cnt == 0 && best_j >= 0 && !rt.d_pool_remap) {
                    tl_kept[t * K + best_j] = 1;
                }
            }
        }
    }

    // In TG multi-token batches (2 <= nt <= 16), even when D-mode didn't cap the pool,
    // collect all already-loaded batch experts so P-mode excluded slots can also remap into
    // already-loaded batch experts at ZERO extra DDR4 weight cost (3-5x higher fold hit rate!).
    const bool use_batch_pool = (!is_pp && nt >= 2 && rt.d_pool_remap);
    if (use_batch_pool && !d_active) {
        std::memset(in_pool, 0, (size_t)E);
        n_pool = 0;
        for (int t = 0; t < nt; ++t) {
            for (int j = 0; j < K; ++j) {
                if (!tl_kept[t * K + j]) continue;
                int e = tl_ids[t * K + j];
                if (e >= 0 && e < E && !in_pool[e]) {
                    in_pool[e] = 1;
                    pool_list[n_pool++] = e;
                }
            }
        }
    }

    // Step 3: Directed scalar-projector folding / pool remapping + L2-energy-preserving renorm for orthogonal drops
    uint8_t seen_new[kMaxExperts];
    if (rt.stats) std::memset(seen_new, 0, (size_t)E);
    int n_new_uniq = 0;

    for (int t = 0; t < nt; ++t) {
        char * id_row = (char *)ids->data + (size_t)t * ids->nb[1];
        char * w_row  = (char *)weights->data + (size_t)t * weights->nb[2];

        int32_t out_id[kMaxK];
        float   out_w[kMaxK];
        float   e_orig = 0.0f;
        for (int j = 0; j < K; ++j) {
            int e = tl_ids[t * K + j];
            if (e >= 0 && e < E) {
                float wh = tl_w[t * K + j] * h_vec[e];
                e_orig += wh * wh;
            }
            if (tl_kept[t * K + j]) {
                out_id[j] = e;
                out_w[j]  = tl_w[t * K + j];
            } else {
                out_id[j] = -1;
                out_w[j]  = 0.0f;
            }
        }

        int n_dropped_tok = 0;
        if (!rt.drop_only) {
            for (int j = 0; j < K; ++j) {
                if (tl_kept[t * K + j]) continue;
                const int s = tl_ids[t * K + j];
                if (s < 0 || s >= E) continue;
                const float ws = tl_w[t * K + j];
                const uint16_t * l_row = l_mat + (size_t)s * E;

                int      best_te   = -1;
                uint16_t best_loss = 65535;
                if ((d_active || use_batch_pool) && rt.d_pool_remap && n_pool > 0) {
                    for (int pi = 0; pi < n_pool; ++pi) {
                        const int te = pool_list[pi];
                        const uint16_t lv = l_row[te];
                        if (lv < best_loss) {
                            best_loss = lv;
                            best_te   = te;
                        }
                    }
                } else {
                    for (int m = 0; m < K; ++m) {
                        if (!tl_kept[t * K + m]) continue;
                        const int te = tl_ids[t * K + m];
                        const uint16_t lv = l_row[te];
                        if (lv < best_loss) {
                            best_loss = lv;
                            best_te   = te;
                        }
                    }
                }

                if (best_te >= 0 && best_loss <= rt.max_loss_u16) {
                    const float s_proj = ggml_fp16_to_fp32(s_mat[(size_t)s * E + best_te]);
                    const float add_w  = ws * s_proj;
                    int existing = -1;
                    for (int m = 0; m < K; ++m) {
                        if (out_id[m] == best_te) { existing = m; break; }
                    }
                    if (existing >= 0) {
                        out_w[existing] += add_w;
                        if (rt.stats) {
                            ++rt.stat_folded;
                            rt.stat_sum_s    += (double)s_proj;
                            rt.stat_sum_loss += (double)best_loss / 65535.0;
                        }
                    } else {
                        out_id[j] = best_te;
                        out_w[j]  = add_w;
                        if (rt.stats) {
                            ++rt.stat_remapped;
                            rt.stat_sum_s    += (double)s_proj;
                            rt.stat_sum_loss += (double)best_loss / 65535.0;
                        }
                    }
                } else {
                    ++n_dropped_tok;
                    if (rt.stats) ++rt.stat_dropped;
                }
            }
        } else {
            for (int j = 0; j < K; ++j) {
                if (!tl_kept[t * K + j] && tl_ids[t * K + j] >= 0) {
                    ++n_dropped_tok;
                    if (rt.stats) ++rt.stat_dropped;
                }
            }
        }

        // L2-energy-preserving rescale when orthogonal experts were dropped (loss > max_loss)
        if (rt.renorm_drop && !rt.drop_only && n_dropped_tok > 0 && e_orig > 0.0f) {
            float e_after = 0.0f;
            for (int j = 0; j < K; ++j) {
                int e = out_id[j];
                if (e >= 0 && e < E) {
                    float wh = out_w[j] * h_vec[e];
                    e_after += wh * wh;
                }
            }
            if (e_after > 1e-12f && e_orig > e_after) {
                float gamma = std::sqrt(e_orig / e_after);
                if (gamma > 1.35f) gamma = 1.35f;
                for (int j = 0; j < K; ++j) {
                    if (out_id[j] >= 0) out_w[j] *= gamma;
                }
            }
        }

        for (int j = 0; j < K; ++j) {
            *(int32_t *)(id_row + (size_t)j * ids->nb[0])    = out_id[j];
            *(float   *)(w_row  + (size_t)j * weights->nb[1]) = out_w[j];
            if (rt.stats && out_id[j] >= 0 && out_id[j] < E && !seen_new[out_id[j]]) {
                seen_new[out_id[j]] = 1;
                ++n_new_uniq;
            }
        }
    }

    if (rt.stats) {
        ++rt.stat_calls;
        rt.stat_orig_uniq += n_orig_uniq;
        rt.stat_new_uniq  += n_new_uniq;
        if ((rt.stat_calls % 2000) == 0) {
            const int64_t tot_ok = rt.stat_folded + rt.stat_remapped;
            const int64_t tot_ex = tot_ok + rt.stat_dropped;
            fprintf(stderr,
                    "exfold[stats]: calls=%lld uniq=%.2f->%.2f (-%.1f%%) fold+remap=%lld+%lld/%lld (%.1f%%) avg_s=%.3f avg_loss=%.3f\n",
                    (long long)rt.stat_calls,
                    (double)rt.stat_orig_uniq / rt.stat_calls,
                    (double)rt.stat_new_uniq  / rt.stat_calls,
                    100.0 * (1.0 - (double)rt.stat_new_uniq / (rt.stat_orig_uniq > 0 ? (double)rt.stat_orig_uniq : 1.0)),
                    (long long)rt.stat_folded, (long long)rt.stat_remapped, (long long)tot_ex,
                    tot_ex > 0 ? 100.0 * (double)tot_ok / (double)tot_ex : 0.0,
                    tot_ok > 0 ? rt.stat_sum_s / tot_ok : 0.0,
                    tot_ok > 0 ? rt.stat_sum_loss / tot_ok : 0.0);
        }
    }
}

void ggml_exfold_cal_observe(const struct ggml_tensor * mmad_tensor, int ith, int nth) {
    ExfoldCalibrator & cal = get_cal();
    if (!cal.active || !mmad_tensor) return;

    const struct ggml_tensor * down    = mmad_tensor->src[0];
    const struct ggml_tensor * weights = mmad_tensor->src[1];
    if (!down || !weights || down->op != GGML_OP_MUL_MAT_ID) return;

    const struct ggml_tensor * down_exps = down->src[0];
    const struct ggml_tensor * ids       = down->src[2];
    if (!down_exps || !ids) return;

    const int layer_id = parse_blk_layer_id(down_exps->name);
    if (layer_id < 0 || layer_id > cal.max_layer || layer_id >= kMaxLayers) return;

    const int E      = (int)down_exps->ne[2];
    const int n_embd = (int)down->ne[0];
    const int K      = (int)down->ne[1];
    const int nt     = (int)down->ne[2];
    if (E <= 1 || E > kMaxExperts || K <= 1 || K > kMaxK || nt <= 0) return;
    if (down->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32) return;

    ExfoldCalLayer & cl = cal.layers[layer_id];
    if (!cl.allocated) {
        std::lock_guard<std::mutex> lk(cal.alloc_mtx);
        if (!cl.allocated) {
            const size_t EE = (size_t)E * (size_t)E;
            cl.C.assign(EE, 0.0);
            cl.U.assign(EE, 0.0);
            cl.V.assign(EE, 0.0);
            cl.cnt.assign(EE, 0u);
            cl.norm_sum.assign((size_t)E, 0.0);
            cl.norm_cnt.assign((size_t)E, 0u);
            if (cal.n_expert == 0) cal.n_expert = E;
            if (layer_id + 1 > cal.n_layers) cal.n_layers = layer_id + 1;
            cl.allocated = true;
        }
    }

    if (ith == 0 && layer_id == 0) {
        cal.n_tokens_layer0.fetch_add((uint64_t)nt, std::memory_order_relaxed);
    }

    struct PairObs {
        int32_t s;
        int32_t t;
        double  wc;
        double  wu;
        double  wv;
    };
    struct NormObs {
        int32_t e;
        double  nrm;
    };
    std::vector<PairObs> local_obs;
    std::vector<NormObs> local_nrm;
    const size_t est_toks = (size_t)((nt + nth - 1) / nth);
    local_obs.reserve(est_toks * (size_t)(K * (K - 1)));
    local_nrm.reserve(est_toks * (size_t)K);

    for (int tok = ith; tok < nt; tok += nth) {
        const char * id_row = (const char *)ids->data + (size_t)tok * ids->nb[1];
        const char * w_row  = (const char *)weights->data + (size_t)tok * weights->nb[2];
        const char * d_tok  = (const char *)down->data + (size_t)tok * down->nb[2];

        int32_t e_arr[kMaxK];
        float   w_arr[kMaxK];
        const float * y_arr[kMaxK];
        int n_val = 0;

        for (int j = 0; j < K; ++j) {
            int32_t e = *(const int32_t *)(id_row + (size_t)j * ids->nb[0]);
            if (e < 0 || e >= E) continue;
            e_arr[n_val] = e;
            w_arr[n_val] = *(const float *)(w_row + (size_t)j * weights->nb[1]);
            y_arr[n_val] = (const float *)(d_tok + (size_t)j * down->nb[1]);
            ++n_val;
        }
        if (n_val < 2) continue;

        double G[kMaxK][kMaxK];
        for (int a = 0; a < n_val; ++a) {
            for (int b = a; b < n_val; ++b) {
                double d = (double)dot_f32_avx2(y_arr[a], y_arr[b], n_embd);
                G[a][b] = d;
                G[b][a] = d;
            }
            if (G[a][a] > 0.0) {
                local_nrm.push_back({ e_arr[a], std::sqrt(G[a][a]) });
            }
        }

        for (int a = 0; a < n_val; ++a) {
            const double wa = (double)w_arr[a];
            const double w2 = wa * wa; // Exact L2 MSE weighting on weighted expert sum
            if (w2 <= 0.0) continue;
            for (int b = 0; b < n_val; ++b) {
                if (a == b) continue;
                local_obs.push_back({ e_arr[a], e_arr[b], w2 * G[a][b], w2 * G[a][a], w2 * G[b][b] });
            }
        }
    }

    if (!local_obs.empty() || !local_nrm.empty()) {
        std::lock_guard<std::mutex> lk(cl.mtx);
        for (const auto & no : local_nrm) {
            cl.norm_sum[no.e] += no.nrm;
            cl.norm_cnt[no.e] += 1u;
        }
        for (const auto & o : local_obs) {
            const size_t idx = (size_t)o.s * E + (size_t)o.t;
            cl.C[idx]   += o.wc;
            cl.U[idx]   += o.wu;
            cl.V[idx]   += o.wv;
            cl.cnt[idx] += 1u;
        }
    }
}

} // extern "C"

// ============================================================================
// Full BASE (PCA-128 Ridge) Two-Pass Streaming Calibrator
//   Pass 1 (GGML_BASE_CAL_PCA_OUT):   accumulates per-layer z_bar covariance -> BCOV
//   Pass 2 (GGML_BASE_CAL_PCA_IN + GGML_BASE_CAL_STATS_OUT):
//          projects z_bar -> p = U_l (z_bar - mu_l) in R^r and accumulates
//          per-(layer, expert) ridge sufficient stats for log(||E_u(z)||_2^2) -> BSTA
// ============================================================================
namespace {

struct BaseCovFileHeader {
    char     magic[4];   // "BCOV"
    uint32_t version;    // 1
    uint32_t n_layers;
    uint32_t n_embd;
    uint64_t n_tokens;
    uint32_t reserved[2];
};

struct BasePcaFileHeader {
    char     magic[4];   // "BPCA"
    uint32_t version;    // 1
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t rank;
    uint32_t reserved;
};

struct BaseStatsFileHeader {
    char     magic[4];   // "BSTA"
    uint32_t version;    // 1
    uint32_t n_layers;
    uint32_t n_expert;
    uint32_t rank;
    uint32_t reserved;
    uint64_t n_tokens;
};

struct BaseCovLayer {
    bool                 allocated = false;
    uint64_t             n_tok     = 0;
    std::vector<double>  sum_z; // [d]
    std::vector<float>   cov;   // [d * d], upper triangle populated during run
};

struct BaseStatLayer {
    bool                  allocated = false;
    std::mutex            mtx[16]; // sharded by (e & 15)
    std::vector<uint64_t> cnt;     // [E]
    std::vector<double>   sum_y;   // [E]
    std::vector<double>   sum_y2;  // [E]
    std::vector<double>   sum_e;   // [E]  (true ||E_u(z)||_2^2 for bias check)
    std::vector<double>   sum_p;   // [E * r]
    std::vector<double>   sum_py;  // [E * r]
    std::vector<float>    G;       // [E * r * r], upper triangle populated during run
};

struct BaseCalibrator {
    bool        initialized = false;
    int         mode        = 0; // 0=off, 1=PCA cov, 2=PCA-projected ridge stats
    int         max_layer   = 39;
    int         n_layers    = 0;
    int         n_expert    = 0;
    int         n_embd      = 0;
    int         rank        = 0;
    std::string out_path;

    // Pass 2 loaded PCA basis: mu[L * d], U[L * r * d]
    std::vector<float> pca_mu;
    std::vector<float> pca_U;

    // Current ubatch scratch (filled in on_input_prep / on_input_work, read in on_output)
    int cur_layer = -1;
    int cur_nt    = 0;
    int cur_d     = 0;
    std::vector<float> z_bar_buf; // [cur_nt * cur_d]
    std::vector<float> p_buf;     // [cur_nt * rank]

    std::atomic<uint64_t> n_tokens_layer0{0};
    BaseCovLayer  cov_layers[kMaxLayers];
    BaseStatLayer stat_layers[kMaxLayers];

    void init_once() {
        if (initialized) return;
        initialized = true;

        const char * ml = std::getenv("GGML_BASE_CAL_MAX_LAYER");
        if (ml && ml[0] != '\0') max_layer = std::atoi(ml);

        const char * pca_out   = std::getenv("GGML_BASE_CAL_PCA_OUT");
        const char * pca_in    = std::getenv("GGML_BASE_CAL_PCA_IN");
        const char * stats_out = std::getenv("GGML_BASE_CAL_STATS_OUT");

        if (pca_in && pca_in[0] != '\0' && stats_out && stats_out[0] != '\0') {
            FILE * f = std::fopen(pca_in, "rb");
            if (!f) {
                fprintf(stderr, "base-cal: ERROR failed to open PCA basis '%s'\n", pca_in);
                return;
            }
            BasePcaFileHeader ph{};
            if (std::fread(&ph, sizeof(ph), 1, f) != 1 ||
                std::memcmp(ph.magic, "BPCA", 4) != 0 || ph.version != 1 ||
                ph.n_layers == 0 || ph.n_layers > (uint32_t)kMaxLayers ||
                ph.n_embd == 0 || ph.n_embd > (uint32_t)kMaxEmbd ||
                ph.rank == 0 || ph.rank > 512) {
                fprintf(stderr, "base-cal: ERROR invalid PCA basis header in '%s'\n", pca_in);
                std::fclose(f);
                return;
            }
            n_layers = (int)ph.n_layers;
            n_embd   = (int)ph.n_embd;
            rank     = (int)ph.rank;
            pca_mu.resize((size_t)n_layers * (size_t)n_embd);
            pca_U.resize((size_t)n_layers * (size_t)rank * (size_t)n_embd);
            bool ok = true;
            for (int l = 0; l < n_layers; ++l) {
                if (std::fread(pca_mu.data() + (size_t)l * n_embd, sizeof(float), (size_t)n_embd, f) != (size_t)n_embd ||
                    std::fread(pca_U.data()  + (size_t)l * rank * n_embd, sizeof(float), (size_t)rank * n_embd, f) != (size_t)rank * n_embd) {
                    ok = false;
                    break;
                }
            }
            std::fclose(f);
            if (!ok) {
                fprintf(stderr, "base-cal: ERROR truncated PCA basis '%s'\n", pca_in);
                pca_mu.clear();
                pca_U.clear();
                return;
            }
            out_path = stats_out;
            mode     = 2;
            std::atexit([]() { save_atexit(); });
            fprintf(stderr, "base-cal[Pass2]: loaded PCA '%s' (%d layers x %d embd -> rank %d) | writing ridge stats -> '%s'\n",
                    pca_in, n_layers, n_embd, rank, out_path.c_str());
            return;
        }

        if (pca_out && pca_out[0] != '\0') {
            out_path = pca_out;
            mode     = 1;
            std::atexit([]() { save_atexit(); });
            fprintf(stderr, "base-cal[Pass1]: recording normalized MoE input covariance -> '%s' (layers 0..%d)\n",
                    out_path.c_str(), max_layer);
        }
    }

    static void save_atexit();
};

static BaseCalibrator g_bcal;
static std::once_flag g_bcal_once;

static inline BaseCalibrator & get_bcal() {
    std::call_once(g_bcal_once, []() { g_bcal.init_once(); });
    return g_bcal;
}

void BaseCalibrator::save_atexit() {
    if (g_bcal.mode == 1) {
        if (g_bcal.n_layers <= 0 || g_bcal.n_embd <= 0) return;
        FILE * f = std::fopen(g_bcal.out_path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "base-cal[Pass1]: ERROR failed to open '%s'\n", g_bcal.out_path.c_str());
            return;
        }
        const int L = g_bcal.n_layers;
        const int d = g_bcal.n_embd;
        BaseCovFileHeader hdr{};
        std::memcpy(hdr.magic, "BCOV", 4);
        hdr.version  = 1;
        hdr.n_layers = (uint32_t)L;
        hdr.n_embd   = (uint32_t)d;
        hdr.n_tokens = g_bcal.n_tokens_layer0.load(std::memory_order_relaxed);
        std::fwrite(&hdr, sizeof(hdr), 1, f);

        std::vector<double> zero_z((size_t)d, 0.0);
        std::vector<float>  zero_c((size_t)d * (size_t)d, 0.0f);
        for (int l = 0; l < L; ++l) {
            BaseCovLayer & cl = g_bcal.cov_layers[l];
            if (cl.allocated) {
                for (int i = 0; i < d; ++i) {
                    for (int j = i + 1; j < d; ++j) {
                        cl.cov[(size_t)j * d + i] = cl.cov[(size_t)i * d + j];
                    }
                }
                std::fwrite(&cl.n_tok, sizeof(uint64_t), 1, f);
                std::fwrite(cl.sum_z.data(), sizeof(double), (size_t)d, f);
                std::fwrite(cl.cov.data(),   sizeof(float),  (size_t)d * (size_t)d, f);
            } else {
                uint64_t z0 = 0;
                std::fwrite(&z0, sizeof(uint64_t), 1, f);
                std::fwrite(zero_z.data(), sizeof(double), (size_t)d, f);
                std::fwrite(zero_c.data(), sizeof(float),  (size_t)d * (size_t)d, f);
            }
        }
        std::fclose(f);
        fprintf(stderr, "base-cal[Pass1]: saved '%s' (%d layers x %d embd, tokens=%llu)\n",
                g_bcal.out_path.c_str(), L, d, (unsigned long long)hdr.n_tokens);
        return;
    }

    if (g_bcal.mode == 2) {
        if (g_bcal.n_layers <= 0 || g_bcal.n_expert <= 0 || g_bcal.rank <= 0) return;
        FILE * f = std::fopen(g_bcal.out_path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "base-cal[Pass2]: ERROR failed to open '%s'\n", g_bcal.out_path.c_str());
            return;
        }
        const int L = g_bcal.n_layers;
        const int E = g_bcal.n_expert;
        const int r = g_bcal.rank;
        BaseStatsFileHeader hdr{};
        std::memcpy(hdr.magic, "BSTA", 4);
        hdr.version  = 1;
        hdr.n_layers = (uint32_t)L;
        hdr.n_expert = (uint32_t)E;
        hdr.rank     = (uint32_t)r;
        hdr.n_tokens = g_bcal.n_tokens_layer0.load(std::memory_order_relaxed);
        std::fwrite(&hdr, sizeof(hdr), 1, f);

        const size_t rr = (size_t)r * (size_t)r;
        uint64_t min_cnt = UINT64_MAX, max_cnt = 0, sum_cnt = 0;
        for (int l = 0; l < L; ++l) {
            BaseStatLayer & sl = g_bcal.stat_layers[l];
            if (!sl.allocated) {
                sl.cnt.assign((size_t)E, 0u);
                sl.sum_y.assign((size_t)E, 0.0);
                sl.sum_y2.assign((size_t)E, 0.0);
                sl.sum_e.assign((size_t)E, 0.0);
                sl.sum_p.assign((size_t)E * (size_t)r, 0.0);
                sl.sum_py.assign((size_t)E * (size_t)r, 0.0);
                sl.G.assign((size_t)E * rr, 0.0f);
            } else {
                for (int e = 0; e < E; ++e) {
                    if (sl.cnt[e] < min_cnt) min_cnt = sl.cnt[e];
                    if (sl.cnt[e] > max_cnt) max_cnt = sl.cnt[e];
                    sum_cnt += sl.cnt[e];
                    float * Ge = sl.G.data() + (size_t)e * rr;
                    for (int i = 0; i < r; ++i) {
                        for (int j = i + 1; j < r; ++j) {
                            Ge[(size_t)j * r + i] = Ge[(size_t)i * r + j];
                        }
                    }
                }
            }
            std::fwrite(sl.cnt.data(),    sizeof(uint64_t), (size_t)E, f);
            std::fwrite(sl.sum_y.data(),  sizeof(double),   (size_t)E, f);
            std::fwrite(sl.sum_y2.data(), sizeof(double),   (size_t)E, f);
            std::fwrite(sl.sum_e.data(),  sizeof(double),   (size_t)E, f);
            std::fwrite(sl.sum_p.data(),  sizeof(double),   (size_t)E * (size_t)r, f);
            std::fwrite(sl.sum_py.data(), sizeof(double),   (size_t)E * (size_t)r, f);
            std::fwrite(sl.G.data(),      sizeof(float),    (size_t)E * rr, f);
        }
        std::fclose(f);
        fprintf(stderr, "base-cal[Pass2]: saved '%s' (%d layers x %d experts x rank %d, tokens=%llu | expert cnt min=%llu avg=%.1f max=%llu)\n",
                g_bcal.out_path.c_str(), L, E, r, (unsigned long long)hdr.n_tokens,
                (unsigned long long)(min_cnt == UINT64_MAX ? 0 : min_cnt),
                (double)sum_cnt / (double)(L * E),
                (unsigned long long)max_cnt);
    }
}

} // namespace

extern "C" {

static int g_ggml_base_cal_active = -1;

int ggml_base_cal_enabled(void) {
    int v = g_ggml_base_cal_active;
    if (v < 0) {
        v = (get_bcal().mode > 0) ? 1 : 0;
        g_ggml_base_cal_active = v;
    }
    return v;
}

void ggml_base_cal_on_input_prep(const struct ggml_tensor * up_exps,
                                 const struct ggml_tensor * cur_z) {
    BaseCalibrator & bc = get_bcal();
    bc.cur_layer = -1;
    bc.cur_nt    = 0;
    if (bc.mode <= 0 || !up_exps || !cur_z || cur_z->type != GGML_TYPE_F32 || !cur_z->data) return;

    const int layer_id = parse_blk_layer_id(up_exps->name);
    if (layer_id < 0 || layer_id > bc.max_layer || layer_id >= kMaxLayers) return;

    const int d  = (int)cur_z->ne[0];
    const int nt = (cur_z->ne[2] > 1) ? (int)cur_z->ne[2] : (int)cur_z->ne[1];
    if (d <= 0 || d > kMaxEmbd || nt <= 0) return;

    if (bc.mode == 2 && (layer_id >= bc.n_layers || d != bc.n_embd)) return;

    if (bc.mode == 1) {
        if (bc.n_embd == 0) bc.n_embd = d;
        if (d != bc.n_embd) return;
        if (layer_id + 1 > bc.n_layers) bc.n_layers = layer_id + 1;
        BaseCovLayer & cl = bc.cov_layers[layer_id];
        if (!cl.allocated) {
            cl.sum_z.assign((size_t)d, 0.0);
            cl.cov.assign((size_t)d * (size_t)d, 0.0f);
            cl.allocated = true;
        }
        cl.n_tok += (uint64_t)nt;
    } else if (bc.mode == 2) {
        const int E = (int)up_exps->ne[2];
        if (E <= 1 || E > kMaxExperts) return;
        if (bc.n_expert == 0) bc.n_expert = E;
        if (E != bc.n_expert) return;
        BaseStatLayer & sl = bc.stat_layers[layer_id];
        if (!sl.allocated) {
            const int r = bc.rank;
            sl.cnt.assign((size_t)E, 0u);
            sl.sum_y.assign((size_t)E, 0.0);
            sl.sum_y2.assign((size_t)E, 0.0);
            sl.sum_e.assign((size_t)E, 0.0);
            sl.sum_p.assign((size_t)E * (size_t)r, 0.0);
            sl.sum_py.assign((size_t)E * (size_t)r, 0.0);
            sl.G.assign((size_t)E * (size_t)r * (size_t)r, 0.0f);
            sl.allocated = true;
        }
        if (bc.p_buf.size() < (size_t)nt * (size_t)bc.rank) {
            bc.p_buf.resize((size_t)nt * (size_t)bc.rank);
        }
    }

    if (bc.z_bar_buf.size() < (size_t)nt * (size_t)d) {
        bc.z_bar_buf.resize((size_t)nt * (size_t)d);
    }
    for (int t = 0; t < nt; ++t) {
        const float * z_row = get_z_row(cur_z, t, nt);
        float * dst = bc.z_bar_buf.data() + (size_t)t * (size_t)d;
        if (!z_row) {
            std::memset(dst, 0, (size_t)d * sizeof(float));
            continue;
        }
        const float nrm2 = dot_f32_avx2(z_row, z_row, d);
        const float inv  = 1.0f / std::sqrt(nrm2 + 1e-12f);
        for (int k = 0; k < d; ++k) dst[k] = z_row[k] * inv;
    }

    if (layer_id == 0) {
        bc.n_tokens_layer0.fetch_add((uint64_t)nt, std::memory_order_relaxed);
    }
    bc.cur_layer = layer_id;
    bc.cur_nt    = nt;
    bc.cur_d     = d;
}

void ggml_base_cal_on_input_work(const struct ggml_tensor * up_exps, int ith, int nth) {
    (void)up_exps;
    BaseCalibrator & bc = get_bcal();
    if (bc.mode <= 0 || bc.cur_layer < 0 || bc.cur_nt <= 0) return;

    const int l  = bc.cur_layer;
    const int nt = bc.cur_nt;
    const int d  = bc.cur_d;

    if (bc.mode == 1) {
        BaseCovLayer & cl = bc.cov_layers[l];
        if (!cl.allocated) return;
        for (int i = ith; i < d; i += nth) {
            double si = 0.0;
            float * row_cov = cl.cov.data() + (size_t)i * (size_t)d;
            for (int t = 0; t < nt; ++t) {
                const float * zt = bc.z_bar_buf.data() + (size_t)t * (size_t)d;
                const float zi = zt[i];
                si += (double)zi;
                saxpy_f32_avx2(row_cov + i, zt + i, zi, d - i);
            }
            cl.sum_z[i] += si;
        }
        return;
    }

    if (bc.mode == 2) {
        const int r = bc.rank;
        const float * mu_l = bc.pca_mu.data() + (size_t)l * (size_t)d;
        const float * U_l  = bc.pca_U.data()  + (size_t)l * (size_t)r * (size_t)d;
        float zc[kMaxEmbd];
        for (int t = ith; t < nt; t += nth) {
            const float * zt = bc.z_bar_buf.data() + (size_t)t * (size_t)d;
            for (int k = 0; k < d; ++k) zc[k] = zt[k] - mu_l[k];
            float * pt = bc.p_buf.data() + (size_t)t * (size_t)r;
            for (int c = 0; c < r; ++c) {
                pt[c] = dot_f32_avx2(U_l + (size_t)c * (size_t)d, zc, d);
            }
        }
    }
}

void ggml_base_cal_on_output(const struct ggml_tensor * mmad_tensor, int ith, int nth) {
    BaseCalibrator & bc = get_bcal();
    if (bc.mode != 2 || bc.cur_layer < 0 || !mmad_tensor) return;

    const struct ggml_tensor * down = mmad_tensor->src[0];
    if (!down || down->op != GGML_OP_MUL_MAT_ID || down->type != GGML_TYPE_F32) return;
    const struct ggml_tensor * down_exps = down->src[0];
    const struct ggml_tensor * ids       = down->src[2];
    if (!down_exps || !ids || ids->type != GGML_TYPE_I32) return;

    const int layer_id = parse_blk_layer_id(down_exps->name);
    if (layer_id != bc.cur_layer) return;

    const int E      = (int)down_exps->ne[2];
    const int n_embd = (int)down->ne[0];
    const int K      = (int)down->ne[1];
    const int nt     = (int)down->ne[2];
    if (E != bc.n_expert || n_embd != bc.cur_d || nt != bc.cur_nt || K <= 0 || K > kMaxK) return;

    BaseStatLayer & sl = bc.stat_layers[layer_id];
    if (!sl.allocated) return;

    const int r = bc.rank;
    const size_t rr = (size_t)r * (size_t)r;

    struct Obs {
        int32_t e;
        int32_t tok;
        double  y;
        double  e_true;
    };
    std::vector<Obs> local_obs;
    local_obs.reserve((size_t)((nt + nth - 1) / nth) * (size_t)K);

    for (int tok = ith; tok < nt; tok += nth) {
        const char * id_row = (const char *)ids->data + (size_t)tok * ids->nb[1];
        const char * d_tok  = (const char *)down->data + (size_t)tok * down->nb[2];
        for (int j = 0; j < K; ++j) {
            const int32_t e = *(const int32_t *)(id_row + (size_t)j * ids->nb[0]);
            if (e < 0 || e >= E) continue;
            const float * y_vec = (const float *)(d_tok + (size_t)j * down->nb[1]);
            const double e_true = (double)dot_f32_avx2(y_vec, y_vec, n_embd);
            const double y_log  = std::log(e_true + 1e-12);
            local_obs.push_back({ e, tok, y_log, e_true });
        }
    }

    // Group by shard (e & 15) to minimize mutex contention across threads
    for (int shard = 0; shard < 16; ++shard) {
        bool any = false;
        for (const auto & o : local_obs) {
            if ((o.e & 15) == shard) { any = true; break; }
        }
        if (!any) continue;
        std::lock_guard<std::mutex> lk(sl.mtx[shard]);
        for (const auto & o : local_obs) {
            if ((o.e & 15) != shard) continue;
            const int e = o.e;
            const float * p = bc.p_buf.data() + (size_t)o.tok * (size_t)r;
            sl.cnt[e]    += 1u;
            sl.sum_y[e]  += o.y;
            sl.sum_y2[e] += o.y * o.y;
            sl.sum_e[e]  += o.e_true;
            double * sp  = sl.sum_p.data()  + (size_t)e * (size_t)r;
            double * spy = sl.sum_py.data() + (size_t)e * (size_t)r;
            for (int k = 0; k < r; ++k) {
                const double pk = (double)p[k];
                sp[k]  += pk;
                spy[k] += pk * o.y;
            }
            float * Ge = sl.G.data() + (size_t)e * rr;
            for (int i = 0; i < r; ++i) {
                saxpy_f32_avx2(Ge + (size_t)i * (size_t)r + i, p + i, p[i], r - i);
            }
        }
    }
}

} // extern "C"
