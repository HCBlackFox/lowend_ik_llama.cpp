#include "llama-ridgefill.h"

#include <algorithm>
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

constexpr uint32_t RF_MAGIC   = 0x4C494652u; // "RFIL"
constexpr uint32_t RF_VERSION = 1u;

struct rf_file_header {
    uint32_t magic;
    uint32_t version;
    int32_t  n_embd;
    int32_t  n_layer_end;
    int32_t  split_layer;
    float    lambda;
};

struct rf_layer_map {
    bool                 valid = false;
    std::vector<float>   scale; // [n_embd]
    std::vector<float>   bias;  // [n_embd]
    std::vector<int8_t>  w_i8;  // [n_embd * n_embd], row-major: row r is w_i8[r * d .. (r+1) * d)
};

struct rf_runtime_state {
    bool                      loaded      = false;
    int32_t                   n_embd      = 0;
    int32_t                   n_layer_end = 0;
    int32_t                   split_layer = -1;
    int32_t                   min_ub      = 64;
    std::vector<rf_layer_map> layers;
};

rf_runtime_state & rf_rt() {
    static rf_runtime_state st;
    return st;
}

void rf_rt_init_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto & st = rf_rt();

        const char * min_ub_env = std::getenv("GGML_RIDGEFILL_MIN_UB");
        if (min_ub_env && min_ub_env[0]) {
            const int v = std::atoi(min_ub_env);
            if (v > 1) st.min_ub = v;
        }

        const char * path = std::getenv("GGML_RIDGEFILL_PATH");
        if (!path || !path[0] || llama_ridgefill_cal_enabled()) {
            return;
        }

        FILE * f = std::fopen(path, "rb");
        if (!f) {
            std::fprintf(stderr, "[ridgefill] ERROR: failed to open '%s'\n", path);
            return;
        }

        rf_file_header hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
                hdr.magic != RF_MAGIC || hdr.version != RF_VERSION ||
                hdr.n_embd <= 0 || hdr.n_embd > 16384 ||
                hdr.n_layer_end <= 0 || hdr.n_layer_end > 256 ||
                hdr.split_layer <= 0 || hdr.split_layer >= hdr.n_layer_end ||
                !std::isfinite(hdr.lambda) || hdr.lambda <= 0) {
            std::fprintf(stderr, "[ridgefill] ERROR: invalid header in '%s'\n", path);
            std::fclose(f);
            return;
        }

        st.n_embd      = hdr.n_embd;
        st.n_layer_end = hdr.n_layer_end;
        st.split_layer = hdr.split_layer;
        st.layers.resize((size_t) hdr.n_layer_end);

        const size_t d = (size_t) hdr.n_embd;
        int32_t loaded_layers = 0;
        for (int32_t il = hdr.split_layer; il < hdr.n_layer_end; ++il) {
            int32_t file_il = -1;
            if (std::fread(&file_il, sizeof(file_il), 1, f) != 1 || file_il != il) {
                std::fprintf(stderr, "[ridgefill] ERROR: corrupt layer index at il=%d\n", il);
                std::fclose(f);
                st.layers.clear();
                return;
            }
            auto & lm = st.layers[(size_t) il];
            lm.scale.resize(d);
            lm.bias.resize(d);
            lm.w_i8.resize(d * d);
            if (std::fread(lm.scale.data(), sizeof(float), d, f) != d ||
                std::fread(lm.bias.data(),  sizeof(float), d, f) != d ||
                std::fread(lm.w_i8.data(),  sizeof(int8_t), d * d, f) != d * d ||
                !std::all_of(lm.scale.begin(), lm.scale.end(), [](float v) { return std::isfinite(v) && v >= 0; }) ||
                !std::all_of(lm.bias.begin(), lm.bias.end(), [](float v) { return std::isfinite(v); })) {
                std::fprintf(stderr, "[ridgefill] ERROR: invalid or truncated layer data at il=%d\n", il);
                std::fclose(f);
                st.layers.clear();
                return;
            }
            lm.valid = true;
            ++loaded_layers;
        }
        std::fclose(f);
        st.loaded = (loaded_layers > 0);

        const double mib = (double) loaded_layers * (double) (d * d + 2 * d * sizeof(float)) / (1024.0 * 1024.0);
        std::fprintf(stderr,
                "[ridgefill] loaded '%s': split=%d/%d, n_embd=%d, maps=%d (%.1f MiB), min_ub=%d\n",
                path, st.split_layer, st.n_layer_end, st.n_embd, loaded_layers, mib, st.min_ub);
    });
}

// Computes dot(w_i8[0..d), x[0..d)) for 4 token columns at once to amortize weight reads.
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
        s0 += wf * x0[k];
        s1 += wf * x1[k];
        s2 += wf * x2[k];
        s3 += wf * x3[k];
    }
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t k = 0; k < d; ++k) {
        const float wf = (float) w[k];
        a0 += wf * x0[k];
        a1 += wf * x1[k];
        a2 += wf * x2[k];
        a3 += wf * x3[k];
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
    for (; k < d; ++k) {
        sum += (float) w[k] * x[k];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int32_t k = 0; k < d; ++k) {
        sum += (float) w[k] * x[k];
    }
    return sum;
#endif
}

void rf_project_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    const int32_t il = (int32_t) (intptr_t) userdata;
    const auto & st = rf_rt();
    if (!st.loaded || il < 0 || il >= (int32_t) st.layers.size() || !st.layers[(size_t) il].valid) {
        return;
    }

    const int32_t d  = (int32_t) a->ne[0];
    const int32_t nt = (int32_t) a->ne[1];
    if (d != st.n_embd || nt <= 0) {
        return;
    }

    const auto & lm = st.layers[(size_t) il];
    const int32_t r0 = (d * ith) / nth;
    const int32_t r1 = (d * (ith + 1)) / nth;
    if (ith == 0 && il == st.split_layer + 1) {
        static std::once_flag first;
        std::call_once(first, [nt]() {
            std::fprintf(stderr, "[ridgefill] executing prefix projection (%d tokens)\n", nt);
        });
    }
    if (r0 >= r1) {
        return;
    }

    const char * src_bytes = (const char *) a->data;
    char       * dst_bytes = (char *) dst->data;
    const size_t src_nb1   = a->nb[1];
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
            const float   s  = rf_dot_i8_x1(w_row, xt, d);
            ((float *) (dst_bytes + (size_t) t * dst_nb1))[r] = s * sc + bi;
        }
    }
}

// ============================================================================
// Single-pass streaming calibration (GGML_RIDGEFILL_CAL=1)
// ============================================================================

struct rf_cal_layer_accum {
    std::vector<double> sum_y; // [d]
    std::vector<double> xty;   // [d * d], row i = X_i, col j = Y_j
};

struct rf_cal_state {
    std::mutex                       mu;
    bool                             active      = false;
    bool                             atexit_reg  = false;
    int32_t                          n_embd      = 0;
    int32_t                          n_layer_end = 0;
    int32_t                          split_layer = -1;
    float                            lambda      = 0.03f;
    std::string                      out_path    = "qwen4_ridgefill.bin";
    int64_t                          n_samples   = 0;
    int32_t                          cur_nt      = 0;
    std::vector<float>               cur_hS;     // [cur_nt * d]
    std::vector<double>              sum_x;      // [d]
    std::vector<rf_cal_layer_accum>  layers;     // indexed by il
};

rf_cal_state & rf_cal() {
    static rf_cal_state st;
    return st;
}

bool cholesky_factor(std::vector<double> & a, int32_t n) {
    // In-place lower-triangular Cholesky: A = L * L^T
    for (int32_t i = 0; i < n; ++i) {
        double * row_i = a.data() + (size_t) i * (size_t) n;
        for (int32_t j = 0; j <= i; ++j) {
            const double * row_j = a.data() + (size_t) j * (size_t) n;
            double sum = row_i[j];
            for (int32_t k = 0; k < j; ++k) {
                sum -= row_i[k] * row_j[k];
            }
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
    return true;
}

// Solve contiguous groups of RHS columns, reusing each entry of L across them.
// The upper triangle holds a copy of L transposed for the backward pass.
void cholesky_solve(const std::vector<double> & L, int n, std::vector<double> & rhs) {
    constexpr int tile = 32;
    const int workers = std::min({8, (int) std::max(1u, std::thread::hardware_concurrency()), (n + tile - 1) / tile});
    auto solve = [&](int worker) {
        for (int j = worker * tile; j < n; j += workers * tile) {
            const int width = std::min(tile, n - j);
            for (int pass = 0; pass < 2; ++pass) {
                for (int row = 0; row < n; ++row) {
                    const int i = pass ? n - 1 - row : row;
                    const double * l = L.data() + (size_t) i * n;
                    double * out = rhs.data() + (size_t) i * n + j;
                    for (int k = pass ? i + 1 : 0; k < (pass ? n : i); ++k) {
                        const double * in = rhs.data() + (size_t) k * n + j;
                        for (int c = 0; c < width; ++c) {
                            out[c] -= l[k] * in[c];
                        }
                    }
                    for (int c = 0; c < width; ++c) out[c] /= l[i];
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
    if (!st.active || st.n_samples < 32 || st.n_embd <= 0) {
        return;
    }

    const int32_t d = st.n_embd;
    const double  N = (double) st.n_samples;

    std::vector<double> mu_x((size_t) d);
    for (int32_t i = 0; i < d; ++i) {
        mu_x[(size_t) i] = st.sum_x[(size_t) i] / N;
    }

    // The split tap accumulated X^T X as its own cross-product.
    const auto & xtx = st.layers[st.split_layer].xty;
    std::vector<double> cxx((size_t) d * (size_t) d, 0.0);
    double trace = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            const double v = xtx[(size_t) i * (size_t) d + (size_t) j] - N * mu_x[(size_t) i] * mu_x[(size_t) j];
            cxx[(size_t) i * (size_t) d + (size_t) j] = v;
            cxx[(size_t) j * (size_t) d + (size_t) i] = v;
            if (i == j) trace += std::max(0.0, v);
        }
    }

    const double ridge_alpha = (double) st.lambda * (trace / (double) d) + 1e-6;
    for (int32_t i = 0; i < d; ++i) {
        cxx[(size_t) i * (size_t) d + (size_t) i] += ridge_alpha;
    }

    if (!cholesky_factor(cxx, d)) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: Cholesky factorization failed (samples=%lld)\n",
                (long long) st.n_samples);
        return;
    }

    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j) cxx[(size_t) j*d+i] = cxx[(size_t) i*d+j];
    }
    std::fprintf(stderr, "[ridgefill-cal] fitting %d maps from %lld tokens\n",
            st.n_layer_end - st.split_layer, (long long) st.n_samples);
    FILE * f = std::fopen(st.out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: cannot open '%s' for writing\n", st.out_path.c_str());
        return;
    }

    rf_file_header hdr{};
    hdr.magic       = RF_MAGIC;
    hdr.version     = RF_VERSION;
    hdr.n_embd      = d;
    hdr.n_layer_end = st.n_layer_end;
    hdr.split_layer = st.split_layer;
    hdr.lambda      = st.lambda;
    std::fwrite(&hdr, sizeof(hdr), 1, f);

    std::vector<float>  scale((size_t) d);
    std::vector<float>  bias((size_t) d);
    std::vector<int8_t> w_i8((size_t) d * (size_t) d);

    for (int32_t il = st.split_layer; il < st.n_layer_end; ++il) {
        auto & acc = st.layers[(size_t) il];
        std::vector<double> mu_y((size_t) d);
        for (int32_t r = 0; r < d; ++r) {
            mu_y[(size_t) r] = acc.sum_y[(size_t) r] / N;
        }

        auto & rhs = acc.xty;
        for (int32_t k = 0; k < d; ++k) {
            for (int32_t r = 0; r < d; ++r) {
                rhs[(size_t) k*d+r] -= N * mu_x[k] * mu_y[r];
            }
        }
        cholesky_solve(cxx, d, rhs);
        for (int32_t r = 0; r < d; ++r) {
            double max_abs = 0.0;
            double dot_mu  = 0.0;
            for (int32_t k = 0; k < d; ++k) {
                const double wv = rhs[(size_t) k*d+r];
                const double av = std::fabs(wv);
                if (av > max_abs) max_abs = av;
                dot_mu += wv * mu_x[(size_t) k];
            }

            const float sc = (max_abs > 1e-12) ? (float) (max_abs / 127.0) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            scale[(size_t) r] = sc;
            bias[(size_t) r]  = (float) (mu_y[(size_t) r] - dot_mu);

            int8_t * w_dst = w_i8.data() + (size_t) r * (size_t) d;
            for (int32_t k = 0; k < d; ++k) {
                int q = (int) std::lround((float) rhs[(size_t) k*d+r] * inv_sc);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                w_dst[(size_t) k] = (int8_t) q;
            }
        }

        std::fwrite(&il, sizeof(il), 1, f);
        std::fwrite(scale.data(), sizeof(float), (size_t) d, f);
        std::fwrite(bias.data(),  sizeof(float), (size_t) d, f);
        std::fwrite(w_i8.data(),  sizeof(int8_t), (size_t) d * (size_t) d, f);
    }

    const bool write_error = std::ferror(f) != 0;
    if (std::fclose(f) != 0 || write_error) {
        std::fprintf(stderr, "[ridgefill-cal] ERROR: failed to save '%s'\n", st.out_path.c_str());
        return;
    }
    std::fprintf(stderr,
            "[ridgefill-cal] saved '%s' (split=%d/%d, n_embd=%d, tokens=%lld, lambda=%.4f)\n",
            st.out_path.c_str(), st.split_layer, st.n_layer_end, d,
            (long long) st.n_samples, st.lambda);
}

void rf_cal_tap_custom_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return; // accumulate cleanly on thread 0 (calibration pass only)
    }

    const uintptr_t packed     = (uintptr_t) userdata;
    const int32_t   il         = (int32_t) ((packed >> 32) & 0xFFFFu);
    const int32_t   split_l    = (int32_t) ((packed >> 16) & 0xFFFFu);
    const int32_t   n_layer_e  = (int32_t) (packed & 0xFFFFu);
    const int32_t   d          = (int32_t) a->ne[0];
    const int32_t   nt         = (int32_t) a->ne[1];
    if (d <= 0 || nt <= 1 || il < split_l || il >= n_layer_e) {
        return;
    }

    auto & st = rf_cal();
    std::lock_guard<std::mutex> lock(st.mu);

    if (!st.active) {
        st.active      = true;
        st.n_embd      = d;
        st.n_layer_end = n_layer_e;
        st.split_layer = split_l;

        const char * lam_env = std::getenv("GGML_RIDGEFILL_LAMBDA");
        if (lam_env && lam_env[0]) {
            const float lv = std::strtof(lam_env, nullptr);
            if (std::isfinite(lv) && lv > 0.0f) st.lambda = lv;
        }
        const char * out_env = std::getenv("GGML_RIDGEFILL_CAL_OUT");
        if (out_env && out_env[0]) {
            st.out_path = out_env;
        }

        st.sum_x.assign((size_t) d, 0.0);
        st.layers.resize((size_t) n_layer_e);
        for (int32_t l = split_l; l < n_layer_e; ++l) {
            st.layers[(size_t) l].sum_y.assign((size_t) d, 0.0);
            st.layers[(size_t) l].xty.assign((size_t) d * (size_t) d, 0.0);
        }

        if (!st.atexit_reg) {
            st.atexit_reg = true;
            std::atexit(rf_cal_finalize_atexit);
        }
    }

    if (d != st.n_embd || n_layer_e != st.n_layer_end || split_l != st.split_layer) {
        return;
    }

    const char * src_bytes = (const char *) a->data;
    const size_t src_nb1   = a->nb[1];

    if (il == split_l) {
        st.cur_nt = nt;
        st.cur_hS.resize((size_t) nt * (size_t) d);
        for (int32_t t = 0; t < nt; ++t) {
            const float * x = (const float *) (src_bytes + (size_t) t * src_nb1);
            std::memcpy(st.cur_hS.data() + (size_t) t * (size_t) d, x, (size_t) d * sizeof(float));
            for (int32_t i = 0; i < d; ++i) {
                st.sum_x[i] += x[i];
            }
        }
        st.n_samples += nt;
    }

    if (st.cur_nt != nt || st.cur_hS.size() < (size_t) nt * (size_t) d) {
        return;
    }

    auto & acc = st.layers[(size_t) il];
    for (int32_t t = 0; t < nt; ++t) {
        const float * y = (const float *) (src_bytes + (size_t) t * src_nb1);
        for (int32_t j = 0; j < d; ++j) {
            acc.sum_y[(size_t) j] += (double) y[j];
        }
    }
    // Keep a small X^T Y tile resident across the microbatch. At the split Y = X.
    for (int i0 = 0; i0 < d; i0 += 16) {
        for (int j0 = 0; j0 < d; j0 += 128) {
            for (int t = 0; t < nt; ++t) {
                const float * x = st.cur_hS.data() + (size_t) t * d;
                const float * y = (const float *) (src_bytes + (size_t) t * src_nb1);
                for (int i = i0; i < std::min(i0 + 16, d); ++i) {
                    const double xi = x[i];
                    double * row = acc.xty.data() + (size_t) i * d;
                    for (int j = j0; j < std::min(j0 + 128, d); ++j) {
                        row[j] += xi * y[j];
                    }
                }
            }
        }
    }
}

} // namespace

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

int32_t llama_ridgefill_split_layer(int32_t n_layer_end) {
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
    return n_layer_end / 2;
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
        int32_t n_layer_end) {
    if (is_mtp || n_outputs != 0) {
        return false; // use the full graph for any requested logits and draft passes
    }
    if (llama_ridgefill_cal_enabled()) {
        return false; // never approximate while calibrating
    }
    rf_rt_init_once();
    const auto & st = rf_rt();
    if (!st.loaded) {
        return false;
    }
    if (n_tokens < st.min_ub) {
        return false;
    }
    if (st.n_embd != n_embd || st.n_layer_end != n_layer_end) {
        return false;
    }
    return st.split_layer > 0 && st.split_layer < n_layer_end;
}

ggml_tensor * llama_ridgefill_build_project(
        ggml_context * ctx0,
        ggml_tensor  * h_S,
        int32_t        il) {
    return ggml_map_custom1(
            ctx0,
            h_S,
            rf_project_custom_op,
            GGML_N_TASKS_MAX,
            (void *) (intptr_t) il);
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
            1,
            (void *) packed);
}
