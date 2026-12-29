#include "llama-ridgefill.h"
#include "llama.h"

#include "iqk/iqk_mul_mat.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

constexpr uint32_t RF_MAGIC      = 0x4C494652u; // "RFIL"
constexpr uint32_t RF_VERSION_V1 = 1u;
constexpr uint32_t RF_VERSION_V2 = 2u;

struct rf_file_header_v1 {
    uint32_t magic;
    uint32_t version;
    int32_t  n_embd;
    int32_t  n_layer_end;
    int32_t  split_layer;
    float    lambda;
};

struct rf_file_header_v2 {
    uint32_t magic;
    uint32_t version;
    int32_t  n_embd;      // d_out
    int32_t  n_layer_end;
    int32_t  split_layer;
    float    lambda;
    int32_t  d_in;        // 4 * n_embd for Qwen4Exp hyper-connections
    int32_t  reserved;
};

struct rf_layer_map {
    bool                 valid = false;
    std::vector<float>   bias;    // [d_out]
    // v1 legacy storage:
    std::vector<float>   scale;   // [d_out]
    std::vector<int8_t>  w_i8;    // [d_out * d_in]
    // v2 fast Q8_0_R8 storage (block-32 scales, repacked for AVX2 iqk_mul_mat):
    std::vector<uint8_t> w_q8_r8; // d_out * ggml_row_size(GGML_TYPE_Q8_0_R8, d_in)
};

struct rf_seq_bounds {
    bool    set        = false;
    int32_t fill_start = 0;
    int32_t fill_end   = 0;
};

struct rf_runtime_state {
    bool                      loaded      = false;
    uint32_t                  version     = 0;
    int32_t                   d_in        = 0;
    int32_t                   d_out       = 0;
    int32_t                   n_layer_end = 0;
    int32_t                   split_layer = -1;
    int32_t                   min_ub      = 64;
    int32_t                   tail_len    = 2048;
    int32_t                   head_len    = 0;
    int32_t                   min_prompt  = 0;
    ggml_type                 vec_dot_type = GGML_TYPE_Q8_0;
    size_t                    q8_r8_row_bytes = 0;
    size_t                    act_q_row_bytes = 0;
    std::vector<rf_layer_map> layers;

    std::mutex                 bounds_mu;
    std::vector<rf_seq_bounds> seq_bounds;
};

rf_runtime_state & rf_rt() {
    static rf_runtime_state st;
    return st;
}

bool rf_load_projector_file(const char * path, rf_runtime_state & st, const char * tag) {
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "[%s] ERROR: failed to open '%s'\n", tag, path);
        return false;
    }

    rf_file_header_v1 h1{};
    if (std::fread(&h1, sizeof(h1), 1, f) != 1 || h1.magic != RF_MAGIC ||
            (h1.version != RF_VERSION_V1 && h1.version != RF_VERSION_V2) ||
            h1.n_embd <= 0 || h1.n_embd > 16384 ||
            h1.n_layer_end <= 0 || h1.n_layer_end > 256 ||
            h1.split_layer <= 0 || h1.split_layer >= h1.n_layer_end ||
            !std::isfinite(h1.lambda) || h1.lambda <= 0.0f) {
        std::fprintf(stderr, "[%s] ERROR: invalid header in '%s'\n", tag, path);
        std::fclose(f);
        return false;
    }

    int32_t d_in  = h1.n_embd;
    int32_t d_out = h1.n_embd;
    if (h1.version == RF_VERSION_V2) {
        int32_t extra[2] = {0, 0};
        if (std::fread(extra, sizeof(int32_t), 2, f) != 2 ||
                extra[0] <= 0 || extra[0] > 65536 || (extra[0] % 32) != 0 || (d_out % 8) != 0) {
            std::fprintf(stderr, "[%s] ERROR: invalid v2 header dimensions in '%s'\n", tag, path);
            std::fclose(f);
            return false;
        }
        d_in = extra[0];
    }

    st.version     = h1.version;
    st.d_in        = d_in;
    st.d_out       = d_out;
    st.n_layer_end = h1.n_layer_end;
    st.split_layer = h1.split_layer;
    st.layers.clear();
    st.layers.resize((size_t) h1.n_layer_end);

    int32_t loaded_layers = 0;
    double  total_bytes   = 0.0;

    if (h1.version == RF_VERSION_V1) {
        const size_t d = (size_t) d_out;
        for (int32_t il = h1.split_layer; il < h1.n_layer_end; ++il) {
            int32_t file_il = -1;
            if (std::fread(&file_il, sizeof(file_il), 1, f) != 1 || file_il != il) {
                std::fprintf(stderr, "[%s] ERROR: corrupt v1 layer index at il=%d\n", tag, il);
                std::fclose(f);
                st.layers.clear();
                return false;
            }
            auto & lm = st.layers[(size_t) il];
            lm.scale.resize(d);
            lm.bias.resize(d);
            lm.w_i8.resize(d * d);
            if (std::fread(lm.scale.data(), sizeof(float), d, f) != d ||
                std::fread(lm.bias.data(),  sizeof(float), d, f) != d ||
                std::fread(lm.w_i8.data(),  sizeof(int8_t), d * d, f) != d * d ||
                !std::all_of(lm.scale.begin(), lm.scale.end(), [](float v) { return std::isfinite(v) && v >= 0.0f; }) ||
                !std::all_of(lm.bias.begin(),  lm.bias.end(),  [](float v) { return std::isfinite(v); })) {
                std::fprintf(stderr, "[%s] ERROR: invalid v1 layer data at il=%d\n", tag, il);
                std::fclose(f);
                st.layers.clear();
                return false;
            }
            lm.valid = true;
            ++loaded_layers;
            total_bytes += (double) (d * d + 2 * d * sizeof(float));
        }
    } else {
        // RFIL v2: portable block-32 Q8_0 on disk -> repacked to native Q8_0_R8 in RAM for fast AVX2 iqk_mul_mat
        const ggml_type_traits_t r8_traits = ggml_internal_get_type_traits(GGML_TYPE_Q8_0_R8);
        const ggml_type_traits_t q8_traits = ggml_internal_get_type_traits(GGML_TYPE_Q8_0);
        st.vec_dot_type    = r8_traits.vec_dot_type;
        st.q8_r8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0_R8, d_in);
        st.act_q_row_bytes = ggml_row_size(st.vec_dot_type, d_in);

        const size_t q8_row_bytes   = ggml_row_size(GGML_TYPE_Q8_0, d_in);
        const size_t q8_layer_bytes = (size_t) d_out * q8_row_bytes;
        const size_t r8_layer_bytes = (size_t) d_out * st.q8_r8_row_bytes;

        std::vector<uint8_t> q8_tmp(q8_layer_bytes);
        std::vector<float>   f32_tmp((size_t) d_out * (size_t) d_in);

        for (int32_t il = h1.split_layer + 1; il < h1.n_layer_end; ++il) {
            int32_t file_il = -1;
            if (std::fread(&file_il, sizeof(file_il), 1, f) != 1 || file_il != il) {
                std::fprintf(stderr, "[%s] ERROR: corrupt v2 layer index at il=%d\n", tag, il);
                std::fclose(f);
                st.layers.clear();
                return false;
            }
            auto & lm = st.layers[(size_t) il];
            lm.bias.resize((size_t) d_out);
            if (std::fread(lm.bias.data(), sizeof(float), (size_t) d_out, f) != (size_t) d_out ||
                std::fread(q8_tmp.data(), 1, q8_layer_bytes, f) != q8_layer_bytes ||
                !std::all_of(lm.bias.begin(), lm.bias.end(), [](float v) { return std::isfinite(v); })) {
                std::fprintf(stderr, "[%s] ERROR: invalid v2 layer data at il=%d\n", tag, il);
                std::fclose(f);
                st.layers.clear();
                return false;
            }
            // Dequantize portable Q8_0 rows -> repack into native Q8_0_R8 (multi-threaded across rows)
            for (int32_t r = 0; r < d_out; ++r) {
                q8_traits.to_float(q8_tmp.data() + (size_t) r * q8_row_bytes,
                        f32_tmp.data() + (size_t) r * (size_t) d_in, d_in);
            }
            lm.w_q8_r8.resize(r8_layer_bytes);
            ggml_quantize_chunk(GGML_TYPE_Q8_0_R8, f32_tmp.data(), lm.w_q8_r8.data(), 0, d_out, d_in, nullptr, nullptr);
            lm.valid = true;
            ++loaded_layers;
            total_bytes += (double) (r8_layer_bytes + (size_t) d_out * sizeof(float));
        }
    }

    std::fclose(f);
    st.loaded = (loaded_layers > 0);
    if (st.loaded) {
        std::fprintf(stderr,
                "[%s] loaded v%u '%s': split=%d/%d, d_in=%d -> d_out=%d, maps=%d (%.1f MiB), "
                "min_ub=%d, tail=%d, head=%d, min_prompt=%d\n",
                tag, st.version, path, st.split_layer, st.n_layer_end, st.d_in, st.d_out,
                loaded_layers, total_bytes / (1024.0 * 1024.0),
                st.min_ub, st.tail_len, st.head_len, st.min_prompt);
    }
    return st.loaded;
}

void rf_rt_init_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto & st = rf_rt();

        auto read_env_int = [](const char * name, int32_t def_val, int32_t min_val) -> int32_t {
            const char * e = std::getenv(name);
            if (!e || !e[0]) return def_val;
            const int32_t v = std::atoi(e);
            return v >= min_val ? v : def_val;
        };

        st.min_ub     = read_env_int("GGML_RIDGEFILL_MIN_UB",     64,   2);
        st.tail_len   = read_env_int("GGML_RIDGEFILL_TAIL",       2048, 0);
        st.head_len   = read_env_int("GGML_RIDGEFILL_HEAD",       0,    0);
        st.min_prompt = read_env_int("GGML_RIDGEFILL_MIN_PROMPT", 0,    0);

        const char * path = std::getenv("GGML_RIDGEFILL_PATH");
        if (!path || !path[0] || llama_ridgefill_cal_enabled()) {
            return;
        }
        rf_load_projector_file(path, st, "ridgefill");
    });
}

// ============================================================================
// Legacy v1 FP32 dot kernels (retained for backwards compatibility with v1 files)
// ============================================================================

inline void rf_dot_i8_x4(
        const int8_t * __restrict w,
        const float  * __restrict x0,
        const float  * __restrict x1,
        const float  * __restrict x2,
        const float  * __restrict x3,
        int32_t d,
        float & s0, float & s1, float & s2, float & s3) {
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int32_t k = 0;
    for (; k + 8 <= d; k += 8) {
        const __m128i w8  = _mm_loadl_epi64((const __m128i *) (w + k));
        const __m256  wf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
        a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
        a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
        a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + k), a3);
    }
    auto hsum = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    s0 = hsum(a0);
    s1 = hsum(a1);
    s2 = hsum(a2);
    s3 = hsum(a3);
    for (; k < d; ++k) {
        const float wf = (float) w[k];
        s0 += wf * x0[k]; s1 += wf * x1[k]; s2 += wf * x2[k]; s3 += wf * x3[k];
    }
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t k = 0; k < d; ++k) {
        const float wf = (float) w[k];
        a0 += wf * x0[k]; a1 += wf * x1[k]; a2 += wf * x2[k]; a3 += wf * x3[k];
    }
    s0 = a0; s1 = a1; s2 = a2; s3 = a3;
#endif
}

inline float rf_dot_i8_x1(const int8_t * __restrict w, const float * __restrict x, int32_t d) {
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps();
    int32_t k = 0;
    for (; k + 8 <= d; k += 8) {
        const __m128i w8 = _mm_loadl_epi64((const __m128i *) (w + k));
        const __m256  wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + k), a0);
    }
    __m128 lo = _mm256_castps256_ps128(a0);
    __m128 hi = _mm256_extractf128_ps(a0, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; k < d; ++k) sum += (float) w[k] * x[k];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t k = 0; k < d; ++k) sum += (float) w[k] * x[k];
    return sum;
#endif
}

// ============================================================================
// Runtime graph ops: Quantize h_S once (v2) -> iqk_mul_mat Q8_0_R8 -> Add bias
// ============================================================================

void rf_quantize_split_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(userdata);
    const auto & st = rf_rt();
    if (!st.loaded || st.version != RF_VERSION_V2) {
        return;
    }
    const int32_t d_in = (int32_t) a->ne[0];
    const int32_t nt   = (int32_t) a->ne[1];
    if (d_in != st.d_in || nt <= 0) {
        return;
    }

    const ggml_type_traits_t qt = ggml_internal_get_type_traits(st.vec_dot_type);
    const char * src_bytes = (const char *) a->data;
    char       * dst_bytes = (char *) dst->data;
    const size_t src_nb1   = a->nb[1];
    const size_t q_stride  = st.act_q_row_bytes;

    for (int32_t t = ith; t < nt; t += nth) {
        const float * x = (const float *) (src_bytes + (size_t) t * src_nb1);
        qt.from_float(x, dst_bytes + (size_t) t * q_stride, d_in);
    }
}

void rf_project_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,   // shape template [d_out, nt] F32
        const struct ggml_tensor * b,   // v2: quantized h_S buffer; v1: F32 h_S [d_in, nt]
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(a);
    const int32_t il = (int32_t) (intptr_t) userdata;
    const auto & st = rf_rt();
    if (!st.loaded || il < 0 || il >= (int32_t) st.layers.size() || !st.layers[(size_t) il].valid) {
        return;
    }

    const int32_t d_out = (int32_t) dst->ne[0];
    const int32_t nt    = (int32_t) dst->ne[1];
    if (d_out != st.d_out || nt <= 0) {
        return;
    }

    if (ith == 0 && il == st.split_layer + 1) {
        static std::once_flag first;
        std::call_once(first, [nt, &st]() {
            std::fprintf(stderr, "[ridgefill] executing v%u prefix projection (%d tokens, d_in=%d -> d_out=%d)\n",
                    st.version, nt, st.d_in, st.d_out);
        });
    }

    const auto & lm = st.layers[(size_t) il];

    if (st.version == RF_VERSION_V2) {
        const long stride_c = (long) (dst->nb[1] / sizeof(float));
        const bool ok = iqk_mul_mat(
                (long) d_out, (long) nt, (long) st.d_in,
                GGML_TYPE_Q8_0_R8, lm.w_q8_r8.data(), (long) st.q8_r8_row_bytes,
                (int) st.vec_dot_type, b->data, (long) st.act_q_row_bytes,
                (float *) dst->data, stride_c, ith, nth);
        GGML_ASSERT(ok && "RidgeFill v2 iqk_mul_mat(Q8_0_R8) failed");
        return;
    }

    // Legacy v1 path (includes bias inline)
    const int32_t d  = st.d_in;
    const int32_t r0 = (d_out * ith) / nth;
    const int32_t r1 = (d_out * (ith + 1)) / nth;
    if (r0 >= r1) {
        return;
    }

    const char * src_bytes = (const char *) b->data;
    char       * dst_bytes = (char *) dst->data;
    const size_t src_nb1   = b->nb[1];
    const size_t dst_nb1   = dst->nb[1];

    for (int32_t r = r0; r < r1; ++r) {
        const int8_t * w_row = lm.w_i8.data() + (size_t) r * (size_t) d;
        const float    sc    = lm.scale[(size_t) r];
        const float    bi    = lm.bias[(size_t) r];

        int32_t t = 0;
        for (; t + 4 <= nt; t += 4) {
            const float * x0 = (const float *) (src_bytes + (size_t) (t + 0) * src_nb1);
            const float * x1 = (const float *) (src_bytes + (size_t) (t + 1) * src_nb1);
            const float * x2 = (const float *) (src_bytes + (size_t) (t + 2) * src_nb1);
            const float * x3 = (const float *) (src_bytes + (size_t) (t + 3) * src_nb1);
            float s0, s1, s2, s3;
            rf_dot_i8_x4(w_row, x0, x1, x2, x3, d, s0, s1, s2, s3);
            ((float *) (dst_bytes + (size_t) (t + 0) * dst_nb1))[r] = s0 * sc + bi;
            ((float *) (dst_bytes + (size_t) (t + 1) * dst_nb1))[r] = s1 * sc + bi;
            ((float *) (dst_bytes + (size_t) (t + 2) * dst_nb1))[r] = s2 * sc + bi;
            ((float *) (dst_bytes + (size_t) (t + 3) * dst_nb1))[r] = s3 * sc + bi;
        }
        for (; t < nt; ++t) {
            const float * xt = (const float *) (src_bytes + (size_t) t * src_nb1);
            ((float *) (dst_bytes + (size_t) t * dst_nb1))[r] = rf_dot_i8_x1(w_row, xt, d) * sc + bi;
        }
    }
}

void rf_add_bias_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(a);
    const int32_t il = (int32_t) (intptr_t) userdata;
    const auto & st = rf_rt();
    if (!st.loaded || il < 0 || il >= (int32_t) st.layers.size() || !st.layers[(size_t) il].valid) {
        return;
    }
    const int32_t d_out = (int32_t) dst->ne[0];
    const int32_t nt    = (int32_t) dst->ne[1];
    const float * bias  = st.layers[(size_t) il].bias.data();
    char        * base  = (char *) dst->data;
    const size_t  nb1   = dst->nb[1];

    for (int32_t t = ith; t < nt; t += nth) {
        float * row = (float *) (base + (size_t) t * nb1);
        int32_t r = 0;
#if defined(__AVX2__)
        for (; r + 8 <= d_out; r += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(row + r), _mm256_loadu_ps(bias + r));
            _mm256_storeu_ps(row + r, v);
        }
#endif
        for (; r < d_out; ++r) {
            row[r] += bias[r];
        }
    }
}

// ============================================================================
// Multi-threaded AVX2 streaming calibration (GGML_RIDGEFILL_CAL=1 -> RFIL v2)
// ============================================================================

struct rf_cal_layer_accum {
    std::vector<double> sum_y; // [d_out]
    std::vector<double> xty;   // [d_in * d_out], row i = X_i, col j = Y_j
};

struct rf_cal_state {
    std::mutex                       mu;
    std::atomic<bool>                initialized{false};
    bool                             active      = false;
    bool                             atexit_reg  = false;
    int32_t                          d_in        = 0;
    int32_t                          d_out       = 0;
    int32_t                          n_layer_end = 0;
    int32_t                          split_layer = -1;
    int32_t                          cal_stride  = 1;
    float                            lambda      = 0.03f;
    std::string                      out_path    = "qwen4_ridgefill_v2.bin";
    int64_t                          n_samples   = 0;
    int32_t                          cur_nt      = 0; // sampled rows in current ubatch
    int32_t                          cur_orig_nt = 0; // original tokens in current ubatch
    std::vector<float>               cur_hS;     // [cur_nt * d_in]
    std::vector<double>              sum_x;      // [d_in]
    std::vector<double>              xtx;        // [d_in * d_in] (lower triangle populated)
    std::vector<rf_cal_layer_accum>  layers;     // indexed by il (il > split_layer)
};

rf_cal_state & rf_cal() {
    static rf_cal_state st;
    return st;
}

// Multi-threaded AVX2 blocked lower-triangular Cholesky: A = L * L^T
bool cholesky_factor_mt(std::vector<double> & a, int32_t n) {
    const int workers = std::min(8, (int) std::max(1u, std::thread::hardware_concurrency()));
    constexpr int B = 64;

    auto dot_pd = [](const double * __restrict p, const double * __restrict q, int32_t len) -> double {
#if defined(__AVX2__)
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        int32_t k = 0;
        for (; k + 8 <= len; k += 8) {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(p + k),     _mm256_loadu_pd(q + k),     s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(p + k + 4), _mm256_loadu_pd(q + k + 4), s1);
        }
        s0 = _mm256_add_pd(s0, s1);
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, s0);
        double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; k < len; ++k) sum += p[k] * q[k];
        return sum;
#else
        double sum = 0.0;
        for (int32_t k = 0; k < len; ++k) sum += p[k] * q[k];
        return sum;
#endif
    };

    for (int32_t jb = 0; jb < n; jb += B) {
        const int32_t jb_end = std::min(jb + B, n);
        // 1. Factor diagonal block [jb..jb_end)
        for (int32_t i = jb; i < jb_end; ++i) {
            double * row_i = a.data() + (size_t) i * (size_t) n;
            for (int32_t j = jb; j <= i; ++j) {
                const double * row_j = a.data() + (size_t) j * (size_t) n;
                double sum = row_i[j] - dot_pd(row_i, row_j, j);
                if (i == j) {
                    if (!std::isfinite(sum) || sum <= 1e-18) {
                        return false;
                    }
                    row_i[j] = std::sqrt(sum);
                } else {
                    row_i[j] = sum / row_j[j];
                }
            }
        }
        if (jb_end >= n) break;

        // 2. Panel solve for rows [jb_end..n), columns [jb..jb_end) in parallel
        const int32_t rem = n - jb_end;
        const int use_w = std::min(workers, std::max(1, rem / 32));
        auto panel_fn = [&](int w) {
            const int32_t i0 = jb_end + (rem * w) / use_w;
            const int32_t i1 = jb_end + (rem * (w + 1)) / use_w;
            for (int32_t i = i0; i < i1; ++i) {
                double * row_i = a.data() + (size_t) i * (size_t) n;
                for (int32_t j = jb; j < jb_end; ++j) {
                    const double * row_j = a.data() + (size_t) j * (size_t) n;
                    double sum = row_i[j] - dot_pd(row_i, row_j, j);
                    row_i[j] = sum / row_j[j];
                }
            }
        };
        std::vector<std::thread> ts;
        for (int w = 1; w < use_w; ++w) ts.emplace_back(panel_fn, w);
        panel_fn(0);
        for (auto & t : ts) t.join();
    }
    return true;
}

// Multi-threaded AVX2 Cholesky solve: solves (L * L^T) * X = RHS, where L is [d_in x d_in]
// (lower triangle = L, upper triangle = L^T) and RHS is [d_in x d_out] row-major.
void cholesky_solve_rect_mt(const std::vector<double> & L, int32_t d_in, int32_t d_out, std::vector<double> & rhs) {
    constexpr int32_t tile = 32;
    const int32_t n_tiles = (d_out + tile - 1) / tile;
    const int workers = std::min({8, (int) std::max(1u, std::thread::hardware_concurrency()), (int) n_tiles});

    auto solve = [&](int worker) {
        for (int32_t j = worker * tile; j < d_out; j += workers * tile) {
            const int32_t width = std::min(tile, d_out - j);
            for (int pass = 0; pass < 2; ++pass) {
                for (int32_t row = 0; row < d_in; ++row) {
                    const int32_t i = pass ? (d_in - 1 - row) : row;
                    const double * l = L.data() + (size_t) i * (size_t) d_in;
                    double * out = rhs.data() + (size_t) i * (size_t) d_out + j;
                    const int32_t k0 = pass ? (i + 1) : 0;
                    const int32_t k1 = pass ? d_in : i;
#if defined(__AVX2__)
                    if (width == 32) {
                        __m256d a0 = _mm256_loadu_pd(out +  0);
                        __m256d a1 = _mm256_loadu_pd(out +  4);
                        __m256d a2 = _mm256_loadu_pd(out +  8);
                        __m256d a3 = _mm256_loadu_pd(out + 12);
                        __m256d a4 = _mm256_loadu_pd(out + 16);
                        __m256d a5 = _mm256_loadu_pd(out + 20);
                        __m256d a6 = _mm256_loadu_pd(out + 24);
                        __m256d a7 = _mm256_loadu_pd(out + 28);
                        for (int32_t k = k0; k < k1; ++k) {
                            const __m256d lk = _mm256_set1_pd(l[k]);
                            const double * in = rhs.data() + (size_t) k * (size_t) d_out + j;
                            a0 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in +  0), a0);
                            a1 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in +  4), a1);
                            a2 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in +  8), a2);
                            a3 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in + 12), a3);
                            a4 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in + 16), a4);
                            a5 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in + 20), a5);
                            a6 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in + 24), a6);
                            a7 = _mm256_fnmadd_pd(lk, _mm256_loadu_pd(in + 28), a7);
                        }
                        const __m256d inv = _mm256_set1_pd(1.0 / l[i]);
                        _mm256_storeu_pd(out +  0, _mm256_mul_pd(a0, inv));
                        _mm256_storeu_pd(out +  4, _mm256_mul_pd(a1, inv));
                        _mm256_storeu_pd(out +  8, _mm256_mul_pd(a2, inv));
                        _mm256_storeu_pd(out + 12, _mm256_mul_pd(a3, inv));
                        _mm256_storeu_pd(out + 16, _mm256_mul_pd(a4, inv));
                        _mm256_storeu_pd(out + 20, _mm256_mul_pd(a5, inv));
                        _mm256_storeu_pd(out + 24, _mm256_mul_pd(a6, inv));
                        _mm256_storeu_pd(out + 28, _mm256_mul_pd(a7, inv));
                        continue;
                    }
#endif
                    for (int32_t k = k0; k < k1; ++k) {
                        const double lk = l[k];
                        const double * in = rhs.data() + (size_t) k * (size_t) d_out + j;
                        for (int32_t c = 0; c < width; ++c) out[c] -= lk * in[c];
                    }
                    const double inv = 1.0 / l[i];
                    for (int32_t c = 0; c < width; ++c) out[c] *= inv;
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int w = 1; w < workers; ++w) threads.emplace_back(solve, w);
    solve(0);
    for (auto & t : threads) t.join();
}

void rf_cal_finalize_atexit() {
    auto & st = rf_cal();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.active || st.n_samples < 32 || st.d_in <= 0 || st.d_out <= 0) {
        return;
    }

    const int32_t d_in  = st.d_in;
    const int32_t d_out = st.d_out;
    const double  N     = (double) st.n_samples;

    std::fprintf(stderr,
            "[ridgefill-cal] factoring %dx%d Gram matrix from %lld sampled tokens (split=%d/%d, lambda=%.4f)...\n",
            d_in, d_in, (long long) st.n_samples, st.split_layer, st.n_layer_end, st.lambda);

    std::vector<double> mu_x((size_t) d_in);
    for (int32_t i = 0; i < d_in; ++i) {
        mu_x[(size_t) i] = st.sum_x[(size_t) i] / N;
    }

    double trace = 0.0;
    for (int32_t i = 0; i < d_in; ++i) {
        double * row_i = st.xtx.data() + (size_t) i * (size_t) d_in;
        for (int32_t j = 0; j <= i; ++j) {
            const double v = row_i[j] - N * mu_x[(size_t) i] * mu_x[(size_t) j];
            row_i[j] = v;
            st.xtx[(size_t) j * (size_t) d_in + (size_t) i] = v;
            if (i == j) trace += std::max(0.0, v);
        }
    }

    const double ridge_alpha = (double) st.lambda * (trace / (double) d_in) + 1e-6;
    for (int32_t i = 0; i < d_in; ++i) {
        st.xtx[(size_t) i * (size_t) d_in + (size_t) i] += ridge_alpha;
    }

    if (!cholesky_factor_mt(st.xtx, d_in)) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: Cholesky factorization failed (samples=%lld)\n",
                (long long) st.n_samples);
        return;
    }
    // Mirror L^T into upper triangle for fast row-major backward substitution
    for (int32_t i = 0; i < d_in; ++i) {
        for (int32_t j = 0; j < i; ++j) {
            st.xtx[(size_t) j * (size_t) d_in + (size_t) i] = st.xtx[(size_t) i * (size_t) d_in + (size_t) j];
        }
    }

    FILE * f = std::fopen(st.out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: cannot open '%s' for writing\n", st.out_path.c_str());
        return;
    }

    rf_file_header_v2 hdr{};
    hdr.magic       = RF_MAGIC;
    hdr.version     = RF_VERSION_V2;
    hdr.n_embd      = d_out;
    hdr.n_layer_end = st.n_layer_end;
    hdr.split_layer = st.split_layer;
    hdr.lambda      = st.lambda;
    hdr.d_in        = d_in;
    hdr.reserved    = 0;
    std::fwrite(&hdr, sizeof(hdr), 1, f);

    const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_in);
    const ggml_type_traits_t q8_traits = ggml_internal_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float>   bias((size_t) d_out);
    std::vector<float>   w_row_f32((size_t) d_in);
    std::vector<uint8_t> w_q8((size_t) d_out * q8_row_bytes);

    const int32_t n_maps = st.n_layer_end - st.split_layer - 1;
    std::fprintf(stderr, "[ridgefill-cal] solving & quantizing %d v2 Q8_0 maps (%dx%d)...\n", n_maps, d_out, d_in);

    for (int32_t il = st.split_layer + 1; il < st.n_layer_end; ++il) {
        auto & acc = st.layers[(size_t) il];
        std::vector<double> mu_y((size_t) d_out);
        for (int32_t r = 0; r < d_out; ++r) {
            mu_y[(size_t) r] = acc.sum_y[(size_t) r] / N;
        }

        auto & rhs = acc.xty; // [d_in x d_out]
        for (int32_t k = 0; k < d_in; ++k) {
            const double nxk = N * mu_x[(size_t) k];
            double * row = rhs.data() + (size_t) k * (size_t) d_out;
            for (int32_t r = 0; r < d_out; ++r) {
                row[r] -= nxk * mu_y[(size_t) r];
            }
        }

        cholesky_solve_rect_mt(st.xtx, d_in, d_out, rhs);

        for (int32_t r = 0; r < d_out; ++r) {
            double dot_mu = 0.0;
            for (int32_t k = 0; k < d_in; ++k) {
                const double wv = rhs[(size_t) k * (size_t) d_out + (size_t) r];
                w_row_f32[(size_t) k] = (float) wv;
                dot_mu += wv * mu_x[(size_t) k];
            }
            bias[(size_t) r] = (float) (mu_y[(size_t) r] - dot_mu);
            q8_traits.from_float(w_row_f32.data(), w_q8.data() + (size_t) r * q8_row_bytes, d_in);
        }

        std::fwrite(&il, sizeof(il), 1, f);
        std::fwrite(bias.data(), sizeof(float), (size_t) d_out, f);
        std::fwrite(w_q8.data(), 1, w_q8.size(), f);
    }

    const bool write_error = std::ferror(f) != 0;
    if (std::fclose(f) != 0 || write_error) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: failed to save '%s'\n", st.out_path.c_str());
        return;
    }
    std::fprintf(stderr,
            "[ridgefill-cal] saved v2 '%s' (split=%d/%d, d_in=%d -> d_out=%d, maps=%d, tokens=%lld, stride=%d, lambda=%.4f)\n",
            st.out_path.c_str(), st.split_layer, st.n_layer_end, d_in, d_out, n_maps,
            (long long) st.n_samples, st.cal_stride, st.lambda);
}

// Fast AVX2 FP32 micro-tiled outer product summed into FP64: acc[i, j] += sum_t X[t, i] * Y[t, j]
// Row range [i_begin, i_end) is owned exclusively by this thread -> zero locks!
void rf_accum_xty_slice(
        const float * __restrict X, int32_t d_in,
        const float * __restrict Y, int32_t d_out, size_t y_stride_f32,
        int32_t m,
        int32_t i_begin, int32_t i_end,
        bool lower_tri_only,
        double * __restrict dst) {
#if defined(__AVX2__)
    for (int32_t i = i_begin; i < i_end; i += 4) {
        const int32_t ir = std::min(4, i_end - i);
        const int32_t j_limit = lower_tri_only ? std::min(d_out, i + ir) : d_out;
        int32_t j = 0;
        if (ir == 4) {
            for (; j + 8 <= j_limit; j += 8) {
                __m256 c0 = _mm256_setzero_ps();
                __m256 c1 = _mm256_setzero_ps();
                __m256 c2 = _mm256_setzero_ps();
                __m256 c3 = _mm256_setzero_ps();
                for (int32_t t = 0; t < m; ++t) {
                    const float * xt = X + (size_t) t * (size_t) d_in + i;
                    const __m256 yv  = _mm256_loadu_ps(Y + (size_t) t * y_stride_f32 + j);
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(xt + 0), yv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(xt + 1), yv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(xt + 2), yv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(xt + 3), yv, c3);
                }
                alignas(32) float buf[4][8];
                _mm256_store_ps(buf[0], c0);
                _mm256_store_ps(buf[1], c1);
                _mm256_store_ps(buf[2], c2);
                _mm256_store_ps(buf[3], c3);
                for (int32_t r = 0; r < 4; ++r) {
                    double * out = dst + (size_t) (i + r) * (size_t) d_out + j;
                    for (int32_t c = 0; c < 8; ++c) out[c] += (double) buf[r][c];
                }
            }
        }
        for (int32_t r = 0; r < ir; ++r) {
            const int32_t ri = i + r;
            const int32_t r_jlim = lower_tri_only ? (ri + 1) : d_out;
            double * out = dst + (size_t) ri * (size_t) d_out;
            for (int32_t jj = (ir == 4 ? j : 0); jj < r_jlim; ++jj) {
                double s = 0.0;
                for (int32_t t = 0; t < m; ++t) {
                    s += (double) X[(size_t) t * (size_t) d_in + ri] * (double) Y[(size_t) t * y_stride_f32 + jj];
                }
                out[jj] += s;
            }
        }
    }
#else
    for (int32_t i = i_begin; i < i_end; ++i) {
        const int32_t j_limit = lower_tri_only ? (i + 1) : d_out;
        double * out = dst + (size_t) i * (size_t) d_out;
        for (int32_t t = 0; t < m; ++t) {
            const double xi = (double) X[(size_t) t * (size_t) d_in + i];
            const float * yt = Y + (size_t) t * y_stride_f32;
            for (int32_t j = 0; j < j_limit; ++j) out[j] += xi * (double) yt[j];
        }
    }
#endif
}

void rf_cal_tap_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(dst);
    const uintptr_t packed    = (uintptr_t) userdata;
    const int32_t   il        = (int32_t) ((packed >> 32) & 0xFFFFu);
    const int32_t   split_l   = (int32_t) ((packed >> 16) & 0xFFFFu);
    const int32_t   n_layer_e = (int32_t) (packed & 0xFFFFu);
    const int32_t   dim       = (int32_t) a->ne[0];
    const int32_t   nt        = (int32_t) a->ne[1];
    if (dim <= 0 || nt <= 1 || il < split_l || il >= n_layer_e) {
        return;
    }

    auto & st = rf_cal();

    // One-time lazy init on first split tap (serialized via mutex)
    if (!st.initialized.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.active && il == split_l) {
            st.active      = true;
            st.d_in        = dim;
            st.d_out       = dim / 4; // Qwen4Exp 4-stream HC; overwritten cleanly on first il > split_l if different
            st.n_layer_end = n_layer_e;
            st.split_layer = split_l;

            const char * lam_env = std::getenv("GGML_RIDGEFILL_LAMBDA");
            if (lam_env && lam_env[0]) {
                const float lv = std::strtof(lam_env, nullptr);
                if (std::isfinite(lv) && lv > 0.0f) st.lambda = lv;
            }
            const char * str_env = std::getenv("GGML_RIDGEFILL_CAL_STRIDE");
            if (str_env && str_env[0]) {
                const int sv = std::atoi(str_env);
                if (sv >= 1) st.cal_stride = sv;
            }
            const char * out_env = std::getenv("GGML_RIDGEFILL_CAL_OUT");
            if (out_env && out_env[0]) {
                st.out_path = out_env;
            }

            st.sum_x.assign((size_t) st.d_in, 0.0);
            st.xtx.assign((size_t) st.d_in * (size_t) st.d_in, 0.0);
            st.layers.resize((size_t) n_layer_e);
            if (!st.atexit_reg) {
                st.atexit_reg = true;
                std::atexit(rf_cal_finalize_atexit);
            }
            std::fprintf(stderr, "[ridgefill-cal] initialized v2 capture: split=%d/%d, d_in=%d, stride=%d, out='%s'\n",
                    st.split_layer, st.n_layer_end, st.d_in, st.cal_stride, st.out_path.c_str());
            st.initialized.store(true, std::memory_order_release);
        }
    }
    if (!st.initialized.load(std::memory_order_acquire)) {
        return;
    }

    const int32_t stride = st.cal_stride;
    const int32_t m      = (nt + stride - 1) / stride;
    const char * src_bytes = (const char *) a->data;
    const size_t src_nb1   = a->nb[1];

    if (il == split_l) {
        if (dim != st.d_in) return;
        // Pack strided X rows locally for fast contiguous AVX2 accumulation (each thread packs only when stride > 1 or non-contig)
        const float * x_ptr = nullptr;
        std::vector<float> x_local;
        if (stride == 1 && src_nb1 == (size_t) dim * sizeof(float)) {
            x_ptr = (const float *) src_bytes;
        } else {
            x_local.resize((size_t) m * (size_t) dim);
            for (int32_t s = 0; s < m; ++s) {
                const int32_t t = s * stride;
                std::memcpy(x_local.data() + (size_t) s * (size_t) dim,
                        src_bytes + (size_t) t * src_nb1, (size_t) dim * sizeof(float));
            }
            x_ptr = x_local.data();
        }

        // Thread 0 updates shared cur_hS, sum_x, and n_samples (ggml has a graph barrier before il == split_l + 1)
        if (ith == 0) {
            st.cur_nt      = m;
            st.cur_orig_nt = nt;
            st.cur_hS.resize((size_t) m * (size_t) dim);
            std::memcpy(st.cur_hS.data(), x_ptr, (size_t) m * (size_t) dim * sizeof(float));
            for (int32_t s = 0; s < m; ++s) {
                const float * xr = x_ptr + (size_t) s * (size_t) dim;
                for (int32_t i = 0; i < dim; ++i) st.sum_x[(size_t) i] += (double) xr[i];
            }
            st.n_samples += m;
        }

        // Balance triangular X^T X work across threads using quadratic partition
        const double total_work = (double) dim * (double) dim;
        const int32_t i0 = (int32_t) std::sqrt(total_work * (double) ith / (double) nth);
        const int32_t i1 = (ith + 1 == nth) ? dim : (int32_t) std::sqrt(total_work * (double) (ith + 1) / (double) nth);
        if (i0 < i1) {
            rf_accum_xty_slice(x_ptr, dim, x_ptr, dim, (size_t) dim, m, i0, i1, /*lower_tri_only=*/true, st.xtx.data());
        }
        return;
    }

    // Late layer il > split_l: a is [d_out, nt]
    if (st.cur_orig_nt != nt || st.cur_nt != m) return;

    auto & acc = st.layers[(size_t) il];
    if (acc.xty.empty()) {
        std::lock_guard<std::mutex> lock(st.mu);
        if (acc.xty.empty()) {
            st.d_out = dim;
            acc.sum_y.assign((size_t) dim, 0.0);
            acc.xty.assign((size_t) st.d_in * (size_t) dim, 0.0);
        }
    }
    if (dim != st.d_out) return;

    const float * y_ptr = nullptr;
    size_t y_stride_f32 = (size_t) dim;
    std::vector<float> y_local;
    if (stride == 1 && (src_nb1 % sizeof(float)) == 0) {
        y_ptr        = (const float *) src_bytes;
        y_stride_f32 = src_nb1 / sizeof(float);
    } else {
        y_local.resize((size_t) m * (size_t) dim);
        for (int32_t s = 0; s < m; ++s) {
            const int32_t t = s * stride;
            std::memcpy(y_local.data() + (size_t) s * (size_t) dim,
                    src_bytes + (size_t) t * src_nb1, (size_t) dim * sizeof(float));
        }
        y_ptr = y_local.data();
    }

    if (ith == 0) {
        for (int32_t s = 0; s < m; ++s) {
            const float * yr = y_ptr + (size_t) s * y_stride_f32;
            for (int32_t j = 0; j < dim; ++j) acc.sum_y[(size_t) j] += (double) yr[j];
        }
    }

    const int32_t i0 = (st.d_in * ith) / nth;
    const int32_t i1 = (st.d_in * (ith + 1)) / nth;
    if (i0 < i1) {
        rf_accum_xty_slice(st.cur_hS.data(), st.d_in, y_ptr, dim, y_stride_f32, m, i0, i1, /*lower_tri_only=*/false, acc.xty.data());
    }
}

// ============================================================================
// Held-out projection accuracy evaluator (GGML_RIDGEFILL_EVAL_PATH)
// ============================================================================

struct rf_eval_state {
    std::mutex          mu;
    bool                init_done  = false;
    bool                atexit_reg = false;
    rf_runtime_state    proj;
    int32_t             cur_nt     = 0;
    std::vector<float>  cur_x_f32;
    std::vector<uint8_t> cur_x_q8;
    std::vector<double> err_sq;
    std::vector<double> ref_sq;
    std::vector<double> cos_sum;
    std::vector<int64_t> tok_cnt;
};

rf_eval_state & rf_eval() {
    static rf_eval_state st;
    return st;
}

void rf_eval_finalize_atexit() {
    auto & ev = rf_eval();
    std::lock_guard<std::mutex> lock(ev.mu);
    if (!ev.proj.loaded) return;
    double tot_err = 0.0, tot_ref = 0.0, tot_cos = 0.0;
    int64_t tot_tok = 0;
    std::fprintf(stderr, "\n=== [ridgefill-eval] Held-out projection accuracy (v%u, split=%d/%d, d_in=%d -> d_out=%d) ===\n",
            ev.proj.version, ev.proj.split_layer, ev.proj.n_layer_end, ev.proj.d_in, ev.proj.d_out);
    for (int32_t il = ev.proj.split_layer + 1; il < ev.proj.n_layer_end; ++il) {
        const int64_t n = ev.tok_cnt[(size_t) il];
        if (n <= 0) continue;
        const double rel_l2 = std::sqrt(ev.err_sq[(size_t) il] / std::max(ev.ref_sq[(size_t) il], 1e-18));
        const double avg_cos = ev.cos_sum[(size_t) il] / (double) n;
        std::fprintf(stderr, "  layer %2d: rel_L2 = %.4f | cos = %.4f (tokens=%lld)\n",
                il, rel_l2, avg_cos, (long long) n);
        tot_err += ev.err_sq[(size_t) il];
        tot_ref += ev.ref_sq[(size_t) il];
        tot_cos += ev.cos_sum[(size_t) il];
        tot_tok += n;
    }
    if (tot_tok > 0) {
        std::fprintf(stderr, "  OVERALL : rel_L2 = %.4f | cos = %.4f (layer-tokens=%lld)\n\n",
                std::sqrt(tot_err / std::max(tot_ref, 1e-18)), tot_cos / (double) tot_tok, (long long) tot_tok);
    }
}

void rf_eval_init_once() {
    auto & ev = rf_eval();
    std::lock_guard<std::mutex> lock(ev.mu);
    if (ev.init_done) return;
    ev.init_done = true;
    const char * path = std::getenv("GGML_RIDGEFILL_EVAL_PATH");
    if (!path || !path[0]) return;
    if (rf_load_projector_file(path, ev.proj, "ridgefill-eval")) {
        const size_t nl = (size_t) ev.proj.n_layer_end;
        ev.err_sq.assign(nl, 0.0);
        ev.ref_sq.assign(nl, 0.0);
        ev.cos_sum.assign(nl, 0.0);
        ev.tok_cnt.assign(nl, 0);
        if (!ev.atexit_reg) {
            ev.atexit_reg = true;
            std::atexit(rf_eval_finalize_atexit);
        }
    }
}

void rf_eval_tap_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    if (ith != 0) return;
    auto & ev = rf_eval();
    if (!ev.proj.loaded) return;

    const uintptr_t packed  = (uintptr_t) userdata;
    const int32_t   il      = (int32_t) ((packed >> 32) & 0xFFFFu);
    const int32_t   split_l = (int32_t) ((packed >> 16) & 0xFFFFu);
    const int32_t   dim     = (int32_t) a->ne[0];
    const int32_t   nt      = (int32_t) a->ne[1];
    if (nt <= 1 || il < split_l || il >= ev.proj.n_layer_end) return;

    std::lock_guard<std::mutex> lock(ev.mu);
    const char * src_bytes = (const char *) a->data;
    const size_t src_nb1   = a->nb[1];

    if (il == split_l) {
        if (dim != ev.proj.d_in) return;
        ev.cur_nt = nt;
        if (ev.proj.version == RF_VERSION_V2) {
            const ggml_type_traits_t qt = ggml_internal_get_type_traits(ev.proj.vec_dot_type);
            ev.cur_x_q8.resize((size_t) nt * ev.proj.act_q_row_bytes);
            for (int32_t t = 0; t < nt; ++t) {
                qt.from_float((const float *) (src_bytes + (size_t) t * src_nb1),
                        ev.cur_x_q8.data() + (size_t) t * ev.proj.act_q_row_bytes, dim);
            }
        } else {
            ev.cur_x_f32.resize((size_t) nt * (size_t) dim);
            for (int32_t t = 0; t < nt; ++t) {
                std::memcpy(ev.cur_x_f32.data() + (size_t) t * (size_t) dim,
                        src_bytes + (size_t) t * src_nb1, (size_t) dim * sizeof(float));
            }
        }
        return;
    }

    if (ev.cur_nt != nt || dim != ev.proj.d_out || !ev.proj.layers[(size_t) il].valid) return;
    const auto & lm = ev.proj.layers[(size_t) il];
    std::vector<float> pred((size_t) nt * (size_t) dim);

    if (ev.proj.version == RF_VERSION_V2) {
        const bool ok = iqk_mul_mat(
                (long) dim, (long) nt, (long) ev.proj.d_in,
                GGML_TYPE_Q8_0_R8, lm.w_q8_r8.data(), (long) ev.proj.q8_r8_row_bytes,
                (int) ev.proj.vec_dot_type, ev.cur_x_q8.data(), (long) ev.proj.act_q_row_bytes,
                pred.data(), (long) dim, 0, 1);
        GGML_ASSERT(ok);
        for (int32_t t = 0; t < nt; ++t) {
            float * p = pred.data() + (size_t) t * (size_t) dim;
            for (int32_t r = 0; r < dim; ++r) p[r] += lm.bias[(size_t) r];
        }
    } else {
        for (int32_t r = 0; r < dim; ++r) {
            const int8_t * w = lm.w_i8.data() + (size_t) r * (size_t) ev.proj.d_in;
            const float sc = lm.scale[(size_t) r];
            const float bi = lm.bias[(size_t) r];
            for (int32_t t = 0; t < nt; ++t) {
                pred[(size_t) t * (size_t) dim + (size_t) r] =
                        rf_dot_i8_x1(w, ev.cur_x_f32.data() + (size_t) t * (size_t) ev.proj.d_in, ev.proj.d_in) * sc + bi;
            }
        }
    }

    for (int32_t t = 0; t < nt; ++t) {
        const float * p = pred.data() + (size_t) t * (size_t) dim;
        const float * y = (const float *) (src_bytes + (size_t) t * src_nb1);
        double es = 0.0, rs = 0.0, ps = 0.0, dot = 0.0;
        for (int32_t r = 0; r < dim; ++r) {
            const double pv = p[r], yv = y[r], dv = pv - yv;
            es  += dv * dv;
            rs  += yv * yv;
            ps  += pv * pv;
            dot += pv * yv;
        }
        ev.err_sq[(size_t) il]  += es;
        ev.ref_sq[(size_t) il]  += rs;
        ev.cos_sum[(size_t) il] += dot / (std::sqrt(ps * rs) + 1e-18);
        ev.tok_cnt[(size_t) il] += 1;
    }
}

} // namespace

// ============================================================================
// Public C API (declared in include/llama.h)
// ============================================================================

void llama_ridgefill_set_prompt_bounds(int32_t seq_id, int32_t n_prompt_tokens) {
    if (seq_id < 0 || seq_id >= 1024) return;
    rf_rt_init_once();
    auto & st = rf_rt();
    if (!st.loaded) return;

    int32_t fill_start = 0;
    int32_t fill_end   = 0;
    if (n_prompt_tokens > 0) {
        const int32_t req_min = std::max(st.min_prompt, st.head_len + st.tail_len + st.min_ub);
        if (n_prompt_tokens >= req_min) {
            fill_start = st.head_len;
            fill_end   = n_prompt_tokens - st.tail_len;
            if (fill_end - fill_start < st.min_ub) {
                fill_start = 0;
                fill_end   = 0;
            }
        }
    }

    std::lock_guard<std::mutex> lock(st.bounds_mu);
    if ((size_t) seq_id >= st.seq_bounds.size()) {
        st.seq_bounds.resize((size_t) seq_id + 1);
    }
    st.seq_bounds[(size_t) seq_id] = { true, fill_start, fill_end };
}

int32_t llama_ridgefill_get_fill_start(int32_t seq_id) {
    rf_rt_init_once();
    auto & st = rf_rt();
    if (!st.loaded || seq_id < 0) return 0;
    std::lock_guard<std::mutex> lock(st.bounds_mu);
    if ((size_t) seq_id >= st.seq_bounds.size() || !st.seq_bounds[(size_t) seq_id].set) return 0;
    return st.seq_bounds[(size_t) seq_id].fill_start;
}

int32_t llama_ridgefill_get_fill_end(int32_t seq_id) {
    rf_rt_init_once();
    auto & st = rf_rt();
    if (!st.loaded || seq_id < 0) return 0;
    std::lock_guard<std::mutex> lock(st.bounds_mu);
    if ((size_t) seq_id >= st.seq_bounds.size() || !st.seq_bounds[(size_t) seq_id].set) return 0;
    return st.seq_bounds[(size_t) seq_id].fill_end;
}

// ============================================================================
// Internal C++ API (declared in src/llama-ridgefill.h)
// ============================================================================

bool llama_ridgefill_is_enabled() {
    rf_rt_init_once();
    return rf_rt().loaded;
}

bool llama_ridgefill_cal_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_RIDGEFILL_CAL");
        return (e != nullptr && std::atoi(e) != 0);
    }();
    return enabled;
}

bool llama_ridgefill_eval_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_RIDGEFILL_EVAL_PATH");
        if (!e || !e[0]) return false;
        rf_eval_init_once();
        return rf_eval().proj.loaded;
    }();
    return enabled;
}

bool llama_ridgefill_uses_4stream() {
    if (llama_ridgefill_cal_enabled()) {
        return true; // v2 calibration always captures 4-stream res_hc
    }
    if (llama_ridgefill_eval_enabled()) {
        return rf_eval().proj.version == RF_VERSION_V2;
    }
    rf_rt_init_once();
    return rf_rt().loaded && rf_rt().version == RF_VERSION_V2;
}

int32_t llama_ridgefill_split_layer(int32_t n_layer_end) {
    if (llama_ridgefill_eval_enabled()) {
        return rf_eval().proj.split_layer;
    }
    rf_rt_init_once();
    if (rf_rt().loaded && rf_rt().split_layer >= 0) {
        return rf_rt().split_layer;
    }
    static const int32_t env_split = []() {
        const char * e = std::getenv("GGML_RIDGEFILL_SPLIT");
        return (e != nullptr && e[0]) ? std::atoi(e) : -1;
    }();
    if (env_split > 0 && env_split < n_layer_end) {
        return env_split;
    }
    return n_layer_end / 2; // 20/40 = 50% (matches paper's Flash-Next 24/48)
}

int32_t llama_ridgefill_min_ub() {
    rf_rt_init_once();
    return rf_rt().min_ub;
}

bool llama_ridgefill_should_fill_ubatch(
        bool    is_mtp,
        int32_t n_tokens,
        int32_t n_outputs,
        int32_t n_embd,
        int32_t hc_mult,
        int32_t n_layer_end,
        int32_t pos_min,
        int32_t pos_max,
        int32_t seq_id,
        bool    all_same_seq) {
    if (is_mtp || n_outputs != 0 || !all_same_seq) {
        return false;
    }
    if (llama_ridgefill_cal_enabled() || llama_ridgefill_eval_enabled()) {
        return false;
    }
    rf_rt_init_once();
    auto & st = rf_rt();
    if (!st.loaded || n_tokens < st.min_ub) {
        return false;
    }
    if (st.d_out != n_embd || st.n_layer_end != n_layer_end) {
        return false;
    }
    if (st.version == RF_VERSION_V2 && st.d_in != hc_mult * n_embd) {
        return false;
    }
    if (st.version == RF_VERSION_V1 && st.d_in != n_embd) {
        return false;
    }
    if (st.split_layer <= 0 || st.split_layer >= n_layer_end) {
        return false;
    }

    // Enforce exact prompt tail / head bounds when caller provided prompt length
    if (seq_id >= 0) {
        std::lock_guard<std::mutex> lock(st.bounds_mu);
        if ((size_t) seq_id < st.seq_bounds.size() && st.seq_bounds[(size_t) seq_id].set) {
            const auto & b = st.seq_bounds[(size_t) seq_id];
            if (b.fill_end <= b.fill_start) {
                return false;
            }
            if (pos_min < b.fill_start || (pos_max + 1) > b.fill_end) {
                return false;
            }
        }
    }
    return true;
}

ggml_tensor * llama_ridgefill_build_quantize(
        ggml_context * ctx0,
        ggml_tensor  * h_S_f32) {
    return ggml_map_custom1(
            ctx0,
            h_S_f32,
            rf_quantize_split_op,
            GGML_N_TASKS_MAX,
            nullptr);
}

ggml_tensor * llama_ridgefill_build_project(
        ggml_context * ctx0,
        ggml_tensor  * shape_ref,
        ggml_tensor  * h_S_rep,
        int32_t        il) {
    ggml_tensor * pred = ggml_map_custom2(
            ctx0,
            shape_ref,
            h_S_rep,
            rf_project_custom_op,
            GGML_N_TASKS_MAX,
            (void *) (intptr_t) il);
    if (rf_rt().version == RF_VERSION_V2) {
        pred = ggml_map_custom1_inplace(
                ctx0,
                pred,
                rf_add_bias_custom_op,
                GGML_N_TASKS_MAX,
                (void *) (intptr_t) il);
    }
    return pred;
}

ggml_tensor * llama_ridgefill_build_cal_tap(
        ggml_context * ctx0,
        ggml_tensor  * cur,
        int32_t        il,
        int32_t        split_layer,
        int32_t        n_layer_end) {
    const uintptr_t packed =
            (((uintptr_t) (uint16_t) il)          << 32) |
            (((uintptr_t) (uint16_t) split_layer) << 16) |
            ((uintptr_t)  (uint16_t) n_layer_end);
    return ggml_map_custom1_inplace(
            ctx0,
            cur,
            rf_cal_tap_custom_op,
            GGML_N_TASKS_MAX,
            (void *) packed);
}

ggml_tensor * llama_ridgefill_build_eval_tap(
        ggml_context * ctx0,
        ggml_tensor  * cur,
        int32_t        il,
        int32_t        split_layer,
        int32_t        n_layer_end) {
    const uintptr_t packed =
            (((uintptr_t) (uint16_t) il)          << 32) |
            (((uintptr_t) (uint16_t) split_layer) << 16) |
            ((uintptr_t)  (uint16_t) n_layer_end);
    return ggml_map_custom1_inplace(
            ctx0,
            cur,
            rf_eval_tap_custom_op,
            1,
            (void *) packed);
}
