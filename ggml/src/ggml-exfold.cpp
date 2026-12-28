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

static constexpr uint32_t kExfoldVersion = 2;
static constexpr int      kMaxLayers     = 128;
static constexpr int      kMaxExperts    = 512;
static constexpr int      kMaxK          = 16;

struct ExfoldFileHeader {
    char     magic[4];    // "EXFD"
    uint32_t version;     // 2 (includes calibrated per-expert output norm vector h[E])
    uint32_t n_layers;
    uint32_t n_expert;
    uint64_t n_tokens;
    uint32_t reserved[2];
};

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
    int      stats       = 0;
    int      drop_only   = 0;     // Ablation switch: 1 = drop without folding (for A/B vs ExFold)
    uint16_t max_loss_u16 = 64879; // 0.99 * 65535
    float    max_loss_f  = 0.99f;

    // Flat storage: [layer * E * E + s * E + t], and h_norm[layer * E + e]
    std::vector<ggml_fp16_t> s_f16;
    std::vector<uint16_t>    loss_u16;
    std::vector<float>       h_norm;

    // Diagnostics counters
    int64_t stat_calls      = 0;
    int64_t stat_orig_uniq  = 0;
    int64_t stat_new_uniq   = 0;
    int64_t stat_folded     = 0;
    int64_t stat_remapped   = 0;
    int64_t stat_dropped    = 0;
    double  stat_sum_s      = 0.0;
    double  stat_sum_loss   = 0.0;

    void init_once() {
        if (initialized) return;
        initialized = true;

        const char * path = std::getenv("GGML_EXFOLD_PATH");
        if (!path || path[0] == '\0') {
            active = false;
            return;
        }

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
        stats        = get_env_i("GGML_EXFOLD_STATS", 0);
        drop_only    = get_env_i("GGML_EXFOLD_DROP_ONLY", 0);
        max_loss_f   = get_env_f("GGML_EXFOLD_MAX_LOSS", 0.99f);
        if (max_loss_f < 0.0f) max_loss_f = 0.0f;
        if (max_loss_f > 1.0f) max_loss_f = 1.0f;
        max_loss_u16 = (uint16_t)std::lround(max_loss_f * 65535.0f);

        if (p_pp <= 0 && p_tg <= 0 && d_pp <= 0 && d_tg <= 0) {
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

        active = true;
        fprintf(stderr,
                "exfold: loaded '%s' v%u (%d layers x %d experts, cal_tokens=%llu) | "
                "P_PP=%d P_TG=%d D_PP=%d D_TG=%d exact_t0=%d d_remap=%d renorm=%d pp_prot=%d max_loss=%.3f layers=[%d..%d]%s\n",
                path, hdr.version, n_layers, n_expert, (unsigned long long)hdr.n_tokens,
                p_pp, p_tg, d_pp, d_tg, exact_t0, d_pool_remap, renorm_drop, pp_protect, max_loss_f, min_layer, max_layer,
                drop_only ? " [DROP_ONLY ABLATION]" : "");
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

static int g_ggml_exfold_active     = -1;
static int g_ggml_exfold_cal_active = -1;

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

void ggml_exfold_apply(const struct ggml_tensor * up_exps,
                       struct ggml_tensor       * ids,
                       struct ggml_tensor       * weights) {
    ExfoldRuntime & rt = get_rt();
    if (!rt.active || !up_exps || !ids || !weights) return;

    const int layer_id = parse_blk_layer_id(up_exps->name);
    if (layer_id < rt.min_layer || layer_id > rt.max_layer || layer_id >= rt.n_layers) return;

    const int E = (int)up_exps->ne[2];
    if (E != rt.n_expert || E > kMaxExperts) return;

    if (ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32) return;
    const int K  = (int)ids->ne[0];
    const int nt = (int)ids->ne[1];
    if (K <= 1 || K > kMaxK || nt <= 0) return;
    if (weights->ne[0] != 1 || weights->ne[1] != K || weights->ne[2] != nt) return;

    const bool is_pp = (nt > 16);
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
        // Protect short PP prompts (nt <= 2*prot) and first/last prot tokens of long PP microbatches
        const bool token_protected = (prot > 0 && (nt <= 2 * prot || t < prot || t >= nt - prot));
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
