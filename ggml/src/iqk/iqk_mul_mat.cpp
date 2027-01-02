// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp fenc=utf-8 :vi
//
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "iqk_config.h"

#if defined IQK_IMPLEMENT

#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <atomic>
#include <type_traits>
#include <vector>
#include <new>
#include <algorithm>
#include <numeric>

#include "ggml-impl.h"
#include "ggml-quants.h"
#include "iqk_mul_mat.h"
#include "iqk_quantize.h"
#include "iqk_flash_impl.h"
#include "iqk_gemm_floats.h"
#include "iqk_gemm_kquants.h"
#include "iqk_gemm_ktquants.h"
#include "iqk_gemm_nt.h"
#include "iqk_gemm_iquants.h"
#include "iqk_gemm_iqk_quants.h"
#include "iqk_gemm_1bit.h"
#include "iqk_gemm_legacy_quants.h"
#include "iqk_utils.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

// clang-format off

// This matrix - vector and matrix - matrix multiplication implementation
// for k-quants, i-quants, and legacy quants, makes prompt processing
// 150-350% faster (depending on quantization type) compared to mainline llama.cpp.
// It is AVX2 and ARM_NEON only for now.
// There are also implementations for fp16/32 x fp16/32 matrix multiplications
// on AVX2 and fp16 x fp16 on ARM_NEON.
//
// Main idea is that unpacking the quants and the block scales to
// be ready for dot products with the corresponding Q8_X quants
// takes time. Hence, if we are performing a QX x Q8_X matrix-matrix
// multiplication (as needed for prompt processing), we can get
// a significant speedup by reusing the unpacked QX quants and scales
// for multiplication with several Q8_X columns.
//
// For fp16/fp32 matri multiplications tiling is used to improve
// performance.

namespace {

struct MulMat {
    std::array<mul_mat_t, IQK_MAX_NY> funcs = {};
    mul_mat_t func16 = nullptr;
    mul_mat_multi_t func_multi = nullptr;
    int func_multi_min_y = 9;
    inline void mul_mat_NxM(int n, const void * vx, size_t bx, DataInfo& info, int nrc_x, int nrc_y) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        if (func_multi && (nrc_y - info.cur_y) >= func_multi_min_y) {
            constexpr int k_y_tile = 128;
            int n_left_y = nrc_y - info.cur_y;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                this_info.row0 += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                int rem_y = n_left_y;
                while (rem_y > 0) {
                    int step_y = rem_y > k_y_tile ? k_y_tile : rem_y;
                    func_multi(n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x, step_y);
                    this_info.cur_y += step_y;
                    rem_y -= step_y;
                }
            }
            info.cur_y = nrc_y;
            return;
        }
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                this_info.row0 += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    func16(n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    this_info.row0 += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        funcs[ny1-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        funcs[ny2-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    this_info.row0 += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        funcs[ny-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            funcs[n_left-1](n, vx, bx, info, nrc_x);
        }
    }
    inline static void gelu(int n, const float * src, float * dst);
    inline static void relu(int n, const float * src, float * dst);
    inline static void silu(int n, const float * src, float * dst);
    inline static void situ(int n, const float * src, float * dst, float beta);
    inline static void situ_up(int n, const float * src, float * dst, float beta);
    inline static void swiglu_oai(int n, const float * src, float * dst);
    inline static void clamp_oai(int n, float *x);
    inline static void activate(ggml_unary_op op, int n, const float * src, float * dst) {
        if      (op == GGML_UNARY_OP_GELU) gelu(n, src, dst);
        else if (op == GGML_UNARY_OP_RELU) relu(n, src, dst);
        else if (op == GGML_UNARY_OP_SILU) silu(n, src, dst);
        else if (op == GGML_UNARY_OP_SWIGLU_OAI) swiglu_oai(n, src, dst);
        else GGML_ABORT("fatal error");
    }
    inline void mul_mat_up_gate_NxM(int n, const void * vx_up, const void * vx_gate, size_t bx,
            const float * up_b, const float * gate_b,
            DataInfo& info, int nrc_x, int nrc_y, int unary_op, float limit,
            float situ_beta, float situ_beta_linear,
            const iqk_exact_cols * aec_up = nullptr, const iqk_exact_cols * aec_gate = nullptr, int row_base = 0) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        auto op = ggml_unary_op(unary_op);
        float tmp[k_x_step*16];
        auto with_aec = [row_base] (const DataInfo & info, const iqk_exact_cols * aec, int ix) {
            DataInfo r = info; if (aec) { r.aec = aec; r.row0 = row_base + ix; } return r;
        };
        auto process = [&tmp, &with_aec, n, op, vx_gate, vx_up, gate_b, up_b, bx, xstep = k_x_step, limit, situ_beta, situ_beta_linear, aec_up, aec_gate] (mul_mat_t func, const DataInfo& this_info, int ix, int this_nrc_x, int ny) {
            func(n, (const void *)((const char *)vx_gate + ix*bx), bx, with_aec(this_info, aec_gate, ix), this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                if (gate_b) {
                    auto b = gate_b + ix;
                    auto x = this_info.dst_row(ky);
                    for (int j = 0; j < this_nrc_x; ++j) x[j] += b[j];
                }
                if (op == GGML_UNARY_OP_SITU_GLU) {
                    situ(this_nrc_x, this_info.dst_row(ky), tmp + ky*xstep, situ_beta);
                } else {
                    activate(op, this_nrc_x, this_info.dst_row(ky), tmp + ky*xstep);
                }
                if (op != GGML_UNARY_OP_SITU_GLU && limit > 1e-6f) {
                    for (int j = 0; j < this_nrc_x; ++j) tmp[ky*xstep + j] = std::min(tmp[ky*xstep + j], limit);
                }
            }
            func(n, (const void *)((const char *)vx_up + ix*bx), bx, with_aec(this_info, aec_up, ix), this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                auto result = this_info.dst_row(ky);
                if (up_b) {
                    auto b = up_b + ix;
                    for (int j = 0; j < this_nrc_x; ++j) result[j] += b[j];
                }
                if (op == GGML_UNARY_OP_SITU_GLU) {
                    if (situ_beta_linear > 0.0f) {
                        situ_up(this_nrc_x, result, result, situ_beta_linear);
                    }
                } else if (op == GGML_UNARY_OP_SWIGLU_OAI) {
                    clamp_oai(this_nrc_x, result);
                } else if (limit > 1e-6f) {
                    for (int j = 0; j < this_nrc_x; ++j) result[j] = std::max(-limit, std::min(limit, result[j]));
                }
                for (int j = 0; j < this_nrc_x; ++j) result[j] *= tmp[ky*xstep + j];
            }
        };
        if (func_multi && (nrc_y - info.cur_y) >= func_multi_min_y) {
            constexpr int k_y_tile = 128;
            alignas(32) float tmp_m[k_x_step * k_y_tile];
            int n_left_y = nrc_y - info.cur_y;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                int rem_y = n_left_y;
                while (rem_y > 0) {
                    int step_y = rem_y > k_y_tile ? k_y_tile : rem_y;
                    func_multi(n, (const void *)((const char *)vx_gate + ix*bx), bx, with_aec(this_info, aec_gate, ix), this_nrc_x, step_y);
                    for (int ky = 0; ky < step_y; ++ky) {
                        if (gate_b) {
                            auto b = gate_b + ix;
                            auto x = this_info.dst_row(ky);
                            for (int j = 0; j < this_nrc_x; ++j) x[j] += b[j];
                        }
                        if (op == GGML_UNARY_OP_SITU_GLU) {
                            situ(this_nrc_x, this_info.dst_row(ky), tmp_m + ky*k_x_step, situ_beta);
                        } else {
                            activate(op, this_nrc_x, this_info.dst_row(ky), tmp_m + ky*k_x_step);
                        }
                        if (op != GGML_UNARY_OP_SITU_GLU && limit > 1e-6f) {
                            for (int j = 0; j < this_nrc_x; ++j) tmp_m[ky*k_x_step + j] = std::min(tmp_m[ky*k_x_step + j], limit);
                        }
                    }
                    func_multi(n, (const void *)((const char *)vx_up + ix*bx), bx, with_aec(this_info, aec_up, ix), this_nrc_x, step_y);
                    for (int ky = 0; ky < step_y; ++ky) {
                        auto result = this_info.dst_row(ky);
                        if (up_b) {
                            auto b = up_b + ix;
                            for (int j = 0; j < this_nrc_x; ++j) result[j] += b[j];
                        }
                        if (op == GGML_UNARY_OP_SITU_GLU) {
                            if (situ_beta_linear > 0.0f) {
                                situ_up(this_nrc_x, result, result, situ_beta_linear);
                            }
                        } else if (op == GGML_UNARY_OP_SWIGLU_OAI) {
                            clamp_oai(this_nrc_x, result);
                        } else if (limit > 1e-6f) {
                            for (int j = 0; j < this_nrc_x; ++j) result[j] = std::max(-limit, std::min(limit, result[j]));
                        }
                        for (int j = 0; j < this_nrc_x; ++j) result[j] *= tmp_m[ky*k_x_step + j];
                    }
                    this_info.cur_y += step_y;
                    rem_y -= step_y;
                }
            }
            info.cur_y = nrc_y;
            return;
        }
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    process(func16, this_info, ix, this_nrc_x, 16);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        process(funcs[ny1-1], this_info, ix, this_nrc_x, ny1);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        process(funcs[ny2-1], this_info, ix, this_nrc_x, ny2);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        process(funcs[ny-1], this_info, ix, this_nrc_x, ny);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                process(funcs[n_left-1], this_info, ix, this_nrc_x, n_left);
            }
        }
    }
    static bool prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny);
    static inline ggml_type is_dequant_better(ggml_type type, int nrc_y) {
        if (type == GGML_TYPE_F8_E4M3_KS) return nrc_y >= 32 ? GGML_TYPE_BF16 : type;
#if defined __AVX2__ && !defined __AVX512F__
        if (type == GGML_TYPE_F8_E4M3_B128) return nrc_y >= 32 ? GGML_TYPE_F32 : type;
#endif
#ifdef __AVX2__
#ifdef HAVE_FANCY_SIMD
        auto q8_k_type = GGML_TYPE_Q8_K_R16;
        constexpr int k_min_nrc_y = 16;
        const int r4_min_ny = 32;
        const int kq_min_ny = r4_min_ny;
        const int iq2_min_ny = r4_min_ny;
        const int iq2_s_min_ny = std::min(16, r4_min_ny);
#else
        auto q8_k_type = GGML_TYPE_Q8_K_R8;
        constexpr int k_min_nrc_y = 32;
        static int g_pp_dequant_ny = -1;
        if (g_pp_dequant_ny < 0) {
            const char * e = std::getenv("GGML_PP_DEQUANT_NY");
            g_pp_dequant_ny = (e != nullptr && std::atoi(e) > 0) ? std::atoi(e) : 32;
        }
        static int g_kquant_direct_pp = -1;
        if (g_kquant_direct_pp < 0) {
            const char * e = std::getenv("GGML_KQUANT_DIRECT_PP");
            g_kquant_direct_pp = (e != nullptr && std::atoi(e) == 0) ? 0 : 1;
        }
        const int r4_min_ny = g_pp_dequant_ny;
        const int kq_min_ny = g_kquant_direct_pp ? 1000000 : r4_min_ny;
#if !defined(HAVE_VNNI256)
        const int iq2_min_ny = kq_min_ny;
        const int iq2_s_min_ny = kq_min_ny;
#else
        const int iq2_min_ny = r4_min_ny;
        const int iq2_s_min_ny = std::min(16, r4_min_ny);
#endif
#endif
        switch (type) {
            case GGML_TYPE_IQ2_XXS: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_XXS_R4: return nrc_y >= iq2_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ2_XS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_XS_R4: return nrc_y >= iq2_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ2_S  : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ2_S_R4: return nrc_y >= iq2_s_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ3_XXS: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_XXS_R4: return nrc_y >= iq2_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ4_XS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_XS_R8: return nrc_y >= kq_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ3_S  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_S_R4: return nrc_y >= kq_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q2_K_R4: return nrc_y >= r4_min_ny ? q8_k_type : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q3_K_R4: return nrc_y >= r4_min_ny ? q8_k_type : type;
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q4_K_R4: return nrc_y >= kq_min_ny ? q8_k_type : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_K_R4: return nrc_y >= kq_min_ny ? q8_k_type : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_K_R4: return nrc_y >= kq_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_K_R4: return nrc_y >= r4_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_K_R4: return nrc_y >= r4_min_ny ? q8_k_type : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_KS_R4: return nrc_y >= 32 ? q8_k_type : type;
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_IQ4_KS_R16: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS_R16: return nrc_y >= 32 ? q8_k_type : type;
#endif
            case GGML_TYPE_IQ4_NT : return nrc_y >= k_min_nrc_y ? GGML_TYPE_Q8_K128_R16 : type;
            case GGML_TYPE_IQ3_NT : return nrc_y >= k_min_nrc_y ? GGML_TYPE_Q8_K128_R16 : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ5_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q4_0_R8 : return nrc_y >= 128 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_MXFP4_R8: return nrc_y >= 128 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_IQ4_NL_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q5_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q6_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
#else
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
#endif
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q8_0_R8: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
#else
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
#endif
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_IQ1_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 16 ? q8_k_type : type;
#else
            case GGML_TYPE_IQ1_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 24 ? GGML_TYPE_Q8_0_R8 : type;
#endif
            case GGML_TYPE_TQ2_T  : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            default: break;
        }
#else
        switch (type) {
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4_R8: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ1_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            default: break;
        }
#endif
        return type;
    }
    static inline int num_rows([[maybe_unused]] ggml_type type) {
#ifdef HAVE_FANCY_SIMD
        switch (type) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ3_S_R4: return 4;
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ2_BN_R4:
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_K_R8:
            case GGML_TYPE_Q2_0_R8: return 8;
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_Q8_0_R16:
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_Q8_K128_R16:
            case GGML_TYPE_MXFP4_R8:
            case GGML_TYPE_IQ4_KS_R16:
            case GGML_TYPE_IQ5_KS_R16:
            case GGML_TYPE_IQ3_KS_R16:
            case GGML_TYPE_Q1_0_G128_R8:
            case GGML_TYPE_PQ2_0_R8:
            case GGML_TYPE_PTQ1_0_R8:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#else
        switch (type) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ3_S_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ2_BN_R4: return 4;
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_MXFP4_R8:
            case GGML_TYPE_Q8_K_R8:
            case GGML_TYPE_Q1_0_G128_R8:
            case GGML_TYPE_PQ2_0_R8:
            case GGML_TYPE_PTQ1_0_R8:
            case GGML_TYPE_Q2_0_R8: return 8;
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_IQ4_KS_R16:
            case GGML_TYPE_IQ5_KS_R16:
            case GGML_TYPE_IQ3_KS_R16:
            case GGML_TYPE_Q8_K128_R16:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#endif
    }
};

template <class T>
struct CacheLineAllocator {
    using value_type = T;
    static constexpr std::align_val_t align{GGML_Q8_K_R16_ALIGN};
    CacheLineAllocator() = default;
    template <class U> CacheLineAllocator(const CacheLineAllocator<U>&) noexcept {}
    T *  allocate  (size_t n)               { return static_cast<T *>(::operator new(n*sizeof(T), align)); }
    void deallocate(T * p, size_t) noexcept { ::operator delete(p, align); }
    template <class U> bool operator==(const CacheLineAllocator<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const CacheLineAllocator<U>&) const noexcept { return false; }
};

using work_buffer_t = std::vector<char, CacheLineAllocator<char>>;

static work_buffer_t & thread_local_work_buffer() {
    thread_local work_buffer_t f;
    return f;
}

bool iqk_convert_repack(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x) {
    if (typeA == GGML_TYPE_F8_E4M3_KS || typeA == GGML_TYPE_F8_E4M3_B128) {
        return iqk_convert_f8(typeA, n, vx, bx, vy, stride_y, nrc_x);
    }


    switch (typeA) {
        case GGML_TYPE_IQ4_NT:
            return iqk_convert_nt4_q8_k128_r16(n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ3_NT:
            return iqk_convert_nt3_q8_k128_r16(n, vx, bx, vy, nrc_x);
        //case GGML_TYPE_F16:
        //case GGML_TYPE_F32:
        //case GGML_TYPE_BF16:
        //case GGML_TYPE_BF16_R16:
        //    return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        //case GGML_TYPE_Q8_K_R8:
        //case GGML_TYPE_Q8_KV:
        //case GGML_TYPE_Q8_KV_R8:
            return iqk_convert_kquants_q8X_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_convert_iquants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_convert_iqk_quants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_dequantize_ktquants(typeA, n, vx, bx, vy, stride_y, nrc_x);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_convert_legacy_quants_q8_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        //case GGML_TYPE_IQ1_S_R4:
        //case GGML_TYPE_IQ1_M_R4:
        //case GGML_TYPE_IQ1_BN:
        //case GGML_TYPE_IQ2_BN:
        //case GGML_TYPE_IQ2_BN_R4:
            return iqk_convert_1bit_q80_r8(typeA, n, vx, bx, vy, nrc_x);

        default:
            break;
    }

    return false;
}

}

extern "C" IQK_API int iqk_dequant_type(int type, int Ny) {
    return MulMat::is_dequant_better(ggml_type(type), Ny);
}

static thread_local std::atomic<int> * g_iqk_tl_dyn_ctr = nullptr;
static thread_local int g_iqk_tl_pp_q7 = 0;

static inline int iqk_get_dyn_chunk_rows() {
    static int val = -1;
    if (val < 0) {
        const char * e = std::getenv("GGML_IQK_DYN_CHUNK");
        val = (e != nullptr) ? std::atoi(e) : 0;
    }
    return val;
}

static inline int iqk_pp_dyn_tile_enabled() {
    static int val = -1;
    if (val < 0) {
        const char * e = std::getenv("GGML_IQK_PP_DYN_TILE");
        val = (e != nullptr) ? std::atoi(e) : 1; // default ON for Ny >= 16 (PP only)
    }
    return val;
}

static inline int iqk_dn_dyn_head_enabled() {
    static int val = -1;
    if (val < 0) {
        const char * e = std::getenv("GGML_DN_DYN_HEAD");
        val = (e != nullptr) ? std::atoi(e) : 1; // default ON: 1-head atomic stealing across 32 heads
    }
    return val;
}

extern "C" IQK_API void iqk_set_dyn_chunk_ctr(void * ctr) {
    g_iqk_tl_dyn_ctr = (std::atomic<int> *)ctr;
}

extern "C" IQK_API void iqk_set_pp_q7_active(int active) {
    g_iqk_tl_pp_q7 = active;
}

extern "C" IQK_API int iqk_get_pp_q7_active(void) {
    return g_iqk_tl_pp_q7;
}

template <typename Work>
static void split_units_and_columns(int nunit, int nrow, int Ny, int max_units, bool split_y, int ith, int nth, const Work& work) {
    if (Ny >= 16 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && iqk_pp_dyn_tile_enabled() && nunit >= nth * 2) {
        int step = max_units > 0 ? max_units : 1;
        while (step > 1 && (nunit / step) < nth * 4) {
            step >>= 1;
        }
        for (;;) {
            const int u = g_iqk_tl_dyn_ctr->fetch_add(step, std::memory_order_relaxed);
            if (u >= nunit) break;
            const int n = std::min(step, nunit - u);
            work(u * nrow, n * nrow, 0, Ny);
        }
        return;
    }
    constexpr int k_y_blk = 8;
    const int64_t nyb   = split_y ? (Ny + k_y_blk - 1)/k_y_blk : 1;
    const int64_t nwork = nunit*nyb;
    const int64_t w_end = nwork*(ith + 1)/nth;
    for (int64_t w = nwork*ith/nth; w < w_end; ) {
        const int u = w/nyb;
        const int b = w - u*nyb;
        if (b == 0 && w + nyb <= w_end) {
            const int n = std::min<int64_t>(max_units, (w_end - w)/nyb);
            work(u*nrow, n*nrow, 0, Ny);
            w += n*nyb;
        } else {
            const int b1 = std::min<int64_t>(nyb, b + (w_end - w));
            work(u*nrow, nrow, b*k_y_blk, std::min<int>(Ny, b1*k_y_blk));
            w += b1 - b;
        }
    }
}

static void mul_mat_f8_ks_repacked(MulMat& mm, int n, const void * vx, size_t bx,
        const void * scales, size_t scale_stride, DataInfo info, int nrc_x, int last_y) {
    const DataInfo out = info;
    mm.mul_mat_NxM(n, vx, bx, info, nrc_x, last_y);
    for (int iy = 0; iy < last_y - out.cur_y; ++iy) {
        float * dst = out.dst_row(iy);
        for (int ix = 0; ix < nrc_x; ++ix) {
            float scale;
            memcpy(&scale, (const char *)scales + ix*scale_stride, sizeof(scale));
            dst[ix] *= scale;
        }
    }
}

static inline bool is_f8_q80(int typeA, int typeB) {
    return (typeA == GGML_TYPE_F8_E4M3_KS || typeA == GGML_TYPE_F8_E4M3_B128) && typeB != GGML_TYPE_F32 && typeB != GGML_TYPE_BF16;
}

static inline ggml_type f8_q80_type(long Nx, int Ny) {
    const auto type = MulMat::is_dequant_better(GGML_TYPE_Q8_0, Ny);
    return Nx%MulMat::num_rows(type) ? GGML_TYPE_Q8_0 : type;
}

static void convert_f8_q80(ggml_type type, int typeA, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, n);
    if (type == GGML_TYPE_Q8_0) {
        iqk_convert_f8_q80(typeA, n, vx, bx, vy, row_size, nrc_x);
        return;
    }
    thread_local work_buffer_t q8;
    if (q8.size() < row_size*nrc_x) q8.resize(row_size*nrc_x);
    iqk_convert_f8_q80(typeA, n, vx, bx, q8.data(), row_size, nrc_x);
    if (!iqk_convert_repack(GGML_TYPE_Q8_0, n, q8.data(), row_size, vy, n, nrc_x)) {
        GGML_ABORT("Fatal error");
    }
}

static bool iqk_mul_mat_aec(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth, const iqk_exact_cols * aec) {

    auto with_aec = [aec] (DataInfo info, int row0, int col0) { info.aec = aec; info.row0 = row0; info.col0 = col0; return info; };

    constexpr int k_min_step = 32;

    MulMat mm;

    size_t row_size_qx = strideA; //*ggml_type_size(ggml_type(typeA));
    size_t row_size_qy = strideB; //*ggml_type_size(ggml_type(typeB));

    const bool f8_q80 = is_f8_q80(typeA, typeB);
    if (Nx/nth < k_min_step && !f8_q80) {
        if (auto dequant_type = MulMat::is_dequant_better(ggml_type(typeA), Ny); Ny >= 64 && dequant_type != ggml_type(typeA) &&
                Nx%MulMat::num_rows(dequant_type) == 0 && MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {
            constexpr int k_y_step = 64;
            const int x_step  = std::max(16, MulMat::num_rows(dequant_type));
            const int ntile_x = (Nx + x_step - 1)/x_step;
            const int ntile_y = (Ny + k_y_step - 1)/k_y_step;
            const int ntile   = ntile_x*ntile_y;
            const int npt     = (ntile + nth - 1)/nth;
            const int first   = ith*npt;
            const int last    = std::min(ntile, first + npt);
            size_t row_size_dq = ggml_row_size(dequant_type, ne00);
            auto& f = thread_local_work_buffer();
            int converted_ix = -1;
            for (int itile = first; itile < last; ++itile) {
                int ix = (itile / ntile_y) * x_step;
                int iy = (itile % ntile_y) * k_y_step;
                int nrc_x = std::min<int>(x_step, Nx - ix);
                int nrc_y = std::min<int>(k_y_step, Ny - iy);
                if (ix != converted_ix) {
                    if (f.size() < row_size_dq*nrc_x) f.resize(row_size_dq*nrc_x);
                    if (!iqk_convert_repack(typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                    converted_ix = ix;
                }
                DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0}, ix, 0);
                if (typeA == GGML_TYPE_F8_E4M3_KS) {
                    mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_dq,
                            (const char *)A + ix*strideA, strideA, info, nrc_x, iy + nrc_y);
                } else {
                    mm.mul_mat_NxM(ne00, f.data(), row_size_dq, info, nrc_x, iy + nrc_y);
                }
            }
            return true;
        }
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        const bool is_float = !mm.func16 && (typeA == GGML_TYPE_F32 || typeA == GGML_TYPE_F16 || typeA == GGML_TYPE_BF16);
        if (int num_rows = is_float ? 1 : MulMat::num_rows(ggml_type(typeA)); Ny <= 16 && (is_float || (num_rows >= 4 && Nx%num_rows == 0))) {
            int nunit = Nx/num_rows;
            const int dyn_rows = iqk_get_dyn_chunk_rows();
            const int step_units = dyn_rows > 0 ? std::max(1, dyn_rows / num_rows) : 0;
            if (step_units > 0 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && nunit >= nth * step_units * 2) {
                for (;;) {
                    int u0 = g_iqk_tl_dyn_ctr->fetch_add(step_units, std::memory_order_relaxed);
                    if (u0 >= nunit) break;
                    int nrc_x = num_rows * std::min(step_units, nunit - u0);
                    int first = u0 * num_rows;
                    DataInfo info = with_aec(DataInfo{C + first, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first, 0);
                    mm.mul_mat_NxM(ne00, (const char *)A + first*row_size_qx, row_size_qx, info, nrc_x, Ny);
                }
                return true;
            }
            int nper  = (nunit + nth - 1)/nth;
            int first = ith*nper;
            if (first < nunit) {
                int nrc_x = num_rows*std::min(nper, nunit - first);
                first *= num_rows;
                DataInfo info = with_aec(DataInfo{C + first, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first, 0);
                mm.mul_mat_NxM(ne00, (const char *)A + first*row_size_qx, row_size_qx, info, nrc_x, Ny);
            }
            return true;
        }
        if (is_float) {
            constexpr int k_tile_x = 16;
            int ntile_x = (Nx + k_tile_x - 1)/k_tile_x;
            int ntile_y = std::max(1, std::min<int>(nth/std::gcd(ntile_x, nth), Ny/8));
            int ntile = ntile_x*ntile_y;
            if (iqk_get_dyn_chunk_rows() > 0 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && ntile >= nth * 2) {
                for (;;) {
                    int itile = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
                    if (itile >= ntile) break;
                    int ix = (itile % ntile_x)*k_tile_x;
                    int nrc_x = std::min<int>(k_tile_x, Nx - ix);
                    int jy = itile / ntile_x;
                    int iy0 = (int)((int64_t)jy*Ny/ntile_y);
                    int iy1 = (int)((int64_t)(jy + 1)*Ny/ntile_y);
                    DataInfo info{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy0, 1, nullptr, 0};
                    mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy1);
                }
                return true;
            }
            for (int itile = ith; itile < ntile; itile += nth) {
                int ix = (itile % ntile_x)*k_tile_x;
                int nrc_x = std::min<int>(k_tile_x, Nx - ix);
                int jy = itile / ntile_x;
                int iy0 = (int)((int64_t)jy*Ny/ntile_y);
                int iy1 = (int)((int64_t)(jy + 1)*Ny/ntile_y);
                DataInfo info{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy0, 1, nullptr, 0};
                mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy1);
            }
            return true;
        }
        const int min_step = Ny <= 16 ? 16 : 32;
        int ntile_x = (Nx + min_step - 1)/min_step;
        int ntile_y = (Ny + min_step - 1)/min_step;
        int ntile   = ntile_x * ntile_y;
        const bool use_dyn_tile = (Ny >= 16 && iqk_pp_dyn_tile_enabled()) || (iqk_get_dyn_chunk_rows() > 0);
        if (use_dyn_tile && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && ntile >= nth * 2) {
            for (;;) {
                int itile = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
                if (itile >= ntile) break;
                int iy = (itile / ntile_x) * min_step;
                int ix = (itile % ntile_x) * min_step;
                int nrc_x = std::min<int>(min_step, Nx - ix);
                int nrc_y = std::min<int>(min_step, Ny - iy);
                DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0}, ix, 0);
                mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy + nrc_y);
            }
            return true;
        }
        for (int itile = ith; itile < ntile; itile += nth) {
            int iy = (itile / ntile_x) * min_step;
            int ix = (itile % ntile_x) * min_step;
            int nrc_x = std::min<int>(min_step, Nx - ix);
            int nrc_y = std::min<int>(min_step, Ny - iy);
            DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0}, ix, 0);
            mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy + nrc_y);
        }
        return true;
    }

    int npt = (Nx + nth - 1)/nth;

    auto etypeA = ggml_type(typeA);
    if (auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : MulMat::is_dequant_better(etypeA, Ny); (npt >= 16 || f8_q80) &&
             dequant_type != etypeA && MulMat::prepare(dequant_type, typeB, ne00, mm, Ny) &&
             Nx%MulMat::num_rows(ggml_type(dequant_type)) == 0) {

        constexpr int k_x_step = 32;

        auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
        GGML_ASSERT(Nx%num_rows == 0);
        size_t row_size_qx = ggml_row_size(dequant_type, ne00);
        size_t row_size_qy = strideB;

        auto& f = thread_local_work_buffer();

        split_units_and_columns(Nx/num_rows, num_rows, Ny, std::max(1, k_x_step/num_rows), true, ith, nth,
                [&](int ix, int nrc_x, int first_y, int last_y) {
            if (f.size() < row_size_qx*nrc_x) f.resize(row_size_qx*nrc_x);
            if (f8_q80) {
                convert_f8_q80(dequant_type, typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), nrc_x);
            } else if (!iqk_convert_repack(typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), ne00, nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, first_y, 1, nullptr, 0}, ix, 0);
            if (typeA == GGML_TYPE_F8_E4M3_KS && !f8_q80) {
                mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_qx,
                        (const char *)A + ix*strideA, strideA, info, nrc_x, last_y);
            } else {
                mm.mul_mat_NxM(ne00, f.data(), row_size_qx, info, nrc_x, last_y);
            }
        });

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }

    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    if (Nx%num_rows) {
        fprintf(stderr, "%s: Nx = %d, Ny = %d, ne00 = %d, num_rows = %d, types = %s, %s\n", __func__, (int)Nx, (int)Ny,
                (int)ne00, num_rows, ggml_type_name(ggml_type(typeA)), ggml_type_name(ggml_type(typeB)));
        GGML_ASSERT(false);
    }
    GGML_ASSERT(Nx%num_rows == 0);

    if (npt <= 16 && nth%2 == 0 && Ny >= 16 && Ny%2 == 0) {
        int nth_new = nth/2;
        auto nrc_x = num_rows*((Nx/num_rows + nth_new - 1)/nth_new);
        if (ith < nth_new) {
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info = with_aec(DataInfo{C + first_x, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x, 0);
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        } else {
            ith -= nth_new;
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info = with_aec(DataInfo{C + first_x + (Ny/2)*stride_C, (const char *)B + (Ny/2)*row_size_qy, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x, Ny/2);
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        }
        return true;
    }

    const int nunit_all = Nx/num_rows;
    if (Ny >= 32 && nth > 1 && (nunit_all % nth) != 0 && nunit_all < nth * 8) {
        // 2D (x, y) balanced thread split (eliminates e.g. 33u/8T = 25% barrier imbalance on N=264 Q8_0_R8)
        const int y_blk = (Ny >= 512) ? 32 : ((Ny >= 128) ? 16 : 8);
        const int64_t nyb   = (Ny + y_blk - 1) / y_blk;
        const int64_t nwork = (int64_t)nunit_all * nyb;
        const int64_t w_end = nwork * (ith + 1) / nth;
        const int max_units = std::max(1, 32 / num_rows);
        for (int64_t w = nwork * ith / nth; w < w_end; ) {
            const int u = (int)(w / nyb);
            const int b = (int)(w - (int64_t)u * nyb);
            if (b == 0 && w + nyb <= w_end) {
                const int n_u = (int)std::min<int64_t>(max_units, (w_end - w) / nyb);
                const int ix  = u * num_rows;
                DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, ix, 0);
                mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx * ix, row_size_qx, info, n_u * num_rows, Ny);
                w += (int64_t)n_u * nyb;
            } else {
                const int b1 = (int)std::min<int64_t>(nyb, b + (w_end - w));
                const int ix = u * num_rows;
                const int first_y = b * y_blk;
                const int last_y  = std::min<int>(Ny, b1 * y_blk);
                DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, first_y, 1, nullptr, 0}, ix, 0);
                mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx * ix, row_size_qx, info, num_rows, last_y);
                w += b1 - b;
            }
        }
        return true;
    }
    const bool pp_dyn = (Ny >= 16 && iqk_pp_dyn_tile_enabled());
    const int dyn_rows = pp_dyn ? 32 : iqk_get_dyn_chunk_rows();
    int step_units = dyn_rows > 0 ? std::max(1, dyn_rows / num_rows) : 0;
    if (pp_dyn && step_units > 1) {
        while (step_units > 1 && (nunit_all / step_units) < nth * 4) {
            step_units >>= 1;
        }
    }
    if (step_units > 0 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && nunit_all >= nth * step_units * 2) {
        for (;;) {
            int u0 = g_iqk_tl_dyn_ctr->fetch_add(step_units, std::memory_order_relaxed);
            if (u0 >= nunit_all) break;
            int nrc_u = std::min(step_units, nunit_all - u0);
            DataInfo info = with_aec(DataInfo{C + u0*num_rows, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, u0*num_rows, 0);
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*u0*num_rows, row_size_qx, info, nrc_u*num_rows, Ny);
        }
        return true;
    }

    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;

    DataInfo info = with_aec(DataInfo{C + first_x*num_rows, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x*num_rows, 0);

    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x*num_rows, row_size_qx, info, nrc_x*num_rows, Ny);

    return true;
}

namespace {
inline uint32_t simple_gcd(uint32_t a, uint32_t b) {
    while (a != b) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
}

extern "C" IQK_API bool iqk_mul_mat(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth) {
    return iqk_mul_mat_aec(Nx, Ny, ne00, typeA, A, strideA, typeB, B, strideB, C, stride_C, ith, nth, nullptr);
}

extern "C" IQK_API bool iqk_mul_mat_4d(long Nx, long Ny, long ne00,
        long ne02, long ne03, long ne12, long ne13,
        long nb02, long nb03, long nb12, long nb13, long nb2, long nb3,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth, const iqk_exact_cols * aec) {

    auto r2 = ne12 / ne02;
    auto r3 = ne13 / ne03;

    if (ne13 == 1 && Ny == 1 && r2 > 1) {
        if (Nx >= 256 && Nx%32 == 0) {
            int nx32 = Nx/32;
            int nchunk = nx32*ne02;
            if (r2 <= IQK_MAX_NY) {
                MulMat mm;
                if (!MulMat::prepare(typeA, typeB, ne00, mm, r2)) return false;
                int ny = mm.funcs.size();
                while (ny > 0 && !mm.funcs[ny-1]) --ny;
                if (ny >= r2) {
                    nchunk = nx32*ne02;
                    for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                        int i02 = ichunk/nx32;
                        int ix = 32*(ichunk - i02*nx32);
                        DataInfo info{C + ix + r2*i02*nb2, (const char *)B + r2*i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                        mm.funcs[r2-1](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), strideA, info, 32);
                    }
                    return true;
                }
            }
            for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                int i02 = ichunk/nx32;
                int ix = ichunk - i02*nx32;
                if (!iqk_mul_mat_aec(32, r2, ne00,
                            typeA, (const char *)A + 32*ix*strideA + i02*nb02, strideA,
                            typeB, (const char *)B + i02*r2*nb12, nb12,
                            C + 32*ix + r2*i02*nb2, nb2, 0, 1, aec)) return false;

            }
            return true;
        }
        int gcd = simple_gcd(ne02, nth);
        int counter = 0;
        for (int64_t i12 = 0; i12 < ne02; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_aec(Nx, r2, ne00,
                            typeA, (const char *)A + i12*nb02, strideA,
                            typeB, (const char *)B + i12*r2*nb12, nb12,
                            C + r2*i12*nb2, nb2,
                            ith/gcd, nth/gcd, aec)) return false;
            }
        }
        return true;
    }

    if (ne13 == 1 && ne12 > 1 && ne12 == ne02 && Ny == 1 && nb02 < strideA) {
        MulMat mm;
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        int n_per_thread = (Nx + nth - 1)/nth;
        int first = ith*n_per_thread;
        if (first >= Nx) return true;
        int last = first + n_per_thread <= Nx ? first + n_per_thread : Nx;
        for (int ix = first; ix < last; ++ix) {
            for (int i02 = 0; i02 < ne02; ++i02) {
                DataInfo info{C + ix + i02*nb2, (const char *)B + i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                mm.funcs[0](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), nb02, info, 1);
            }
        }
        return true;
    }

    if (ne12 > 1 || ne13 > 1) {
        g_iqk_tl_dyn_ctr = nullptr;
    }

    int gcd = simple_gcd(ne12*ne13, nth);
    int counter = 0;
    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_aec(Nx, Ny, ne00,
                            typeA, (const char *)A + i12/r2*nb02 + i13/r3*nb03, strideA,
                            typeB, (const char *)B + i12*nb12 + i13*nb13, strideB,
                            C + i12*nb2 + i13*nb3, stride_C,
                            ith/gcd, nth/gcd, aec)) return false;
            }
        }
    }
    return true;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long Nx, long Ny, long ne00, int ne11,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, int ith, int nth) {
    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    assert(row_mapping != nullptr);

    MulMat mm;

    auto etypeA = ggml_type(typeA);
    //auto etypeB = ggml_type(typeB);
    const bool f8_q80 = is_f8_q80(typeA, typeB);
    auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : MulMat::is_dequant_better(etypeA, Ny);
    //if (etypeB != GGML_TYPE_F32) {
    //    if (ith == 0) printf("%s: typeA = %s, typeB = %s, dequant_type = %s\n", __func__, ggml_type_name(etypeA), ggml_type_name(etypeB), ggml_type_name(dequant_type));
    //}
    if (dequant_type != etypeA && Nx%MulMat::num_rows(dequant_type) == 0 &&
        MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {

        constexpr int k_x_step = 32;

        auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
        GGML_ASSERT(Nx%num_rows == 0);
        auto nrc_x = (Nx/num_rows + nth - 1)/nth;
        auto first_x = ith*nrc_x;
        if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
        first_x *= num_rows;
        nrc_x   *= num_rows;

        size_t row_size_qx = ggml_row_size(dequant_type, ne00);
        size_t row_size_qy = strideB;

        DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float), row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};

        auto& f = thread_local_work_buffer();

        for (int ix = 0; ix < nrc_x; ix += k_x_step) {
            auto this_info = info;
            this_info.s += ix;
            int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
            if (f.size() < row_size_qx*this_nrc_x) f.resize(row_size_qx*this_nrc_x);
            if (f8_q80) {
                convert_f8_q80(dequant_type, typeA, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), this_nrc_x);
            } else if (!iqk_convert_repack(typeA, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), ne00, this_nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            if (typeA == GGML_TYPE_F8_E4M3_KS && !f8_q80) {
                mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_qx,
                        (const char *)A + (first_x + ix)*strideA, strideA, this_info, this_nrc_x, Ny);
            } else {
                mm.mul_mat_NxM(ne00, f.data(), row_size_qx, this_info, this_nrc_x, Ny);
            }
        }

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;
    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    GGML_ASSERT(Nx%num_rows == 0);
    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
    first_x *= num_rows;
    nrc_x *= num_rows;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny);
    return true;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA,
        int typeB, const void * B, long strideB,
        const char * up_b_c, const char * gate_b_c,
        float * C, long nb1, long nb2, const void * vrow_mapping, float limit,
        float situ_beta, float situ_beta_linear, int ith, int nth,
        const iqk_exact_cols * aec_up, const iqk_exact_cols * aec_gate) {

    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    //assert(row_mapping != nullptr);
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;

    MulMat mm;


    auto etypeA = ggml_type(typeA);
    const bool f8_q80 = is_f8_q80(typeA, typeB);
    if (auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : typeA == GGML_TYPE_F8_E4M3_KS ? etypeA : MulMat::is_dequant_better(etypeA, Ny); dequant_type != etypeA) {
        if (MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {

            constexpr int k_x_step = 64;

            auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
            GGML_ASSERT(Nx%num_rows == 0);
            size_t row_size_qx = ggml_row_size(dequant_type, ne00);
            size_t row_size_qy = strideB;

            auto& f = thread_local_work_buffer();

            split_units_and_columns(Nx/num_rows, num_rows, Ny, std::max(1, k_x_step/num_rows), !row_mapping, ith, nth,
                    [&](int ix, int nrc_x, int first_y, int last_y) {
                if (f.size() < 2*row_size_qx*nrc_x) f.resize(2*row_size_qx*nrc_x);
                auto Xu = f.data();
                auto Xg = f.data() + row_size_qx*nrc_x;
                if (f8_q80) {
                    convert_f8_q80(dequant_type, typeA, ne00, (const char *)Aup   + ix*strideA, strideA, Xu, nrc_x);
                    convert_f8_q80(dequant_type, typeA, ne00, (const char *)Agate + ix*strideA, strideA, Xg, nrc_x);
                } else {
                    if (!iqk_convert_repack(typeA, ne00, (const char *)Aup   + ix*strideA, strideA, Xu, ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                    if (!iqk_convert_repack(typeA, ne00, (const char *)Agate + ix*strideA, strideA, Xg, ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                }
                auto up_b   = up_b_c   ? (const float *)up_b_c + ix : nullptr;
                auto gate_b = gate_b_c ? (const float *)gate_b_c + ix : nullptr;
                DataInfo info{C + ix, (const char *)B, nb1/sizeof(float), row_size_qy, first_y, ne11, row_mapping, nb2/sizeof(float)};
                mm.mul_mat_up_gate_NxM(ne00, Xu, Xg, row_size_qx, up_b, gate_b, info, nrc_x, last_y, unary_op, limit, situ_beta, situ_beta_linear,
                        aec_up, aec_gate, ix);
            });

            return true;
        }

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    GGML_ASSERT(Nx%num_rows == 0);
    const int nunit_ug = Nx / num_rows;
    if (!row_mapping && Ny >= 16 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && iqk_pp_dyn_tile_enabled() && nunit_ug >= nth * 2) {
        int step_u = std::max(1, 32 / num_rows);
        while (step_u > 1 && (nunit_ug / step_u) < nth * 4) {
            step_u >>= 1;
        }
        for (;;) {
            const int u0 = g_iqk_tl_dyn_ctr->fetch_add(step_u, std::memory_order_relaxed);
            if (u0 >= nunit_ug) break;
            const int nrc_u = std::min(step_u, nunit_ug - u0);
            const long first_x = (long)u0 * num_rows;
            const long nrc_x   = (long)nrc_u * num_rows;
            DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
                row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
            auto up_b   = up_b_c   ? (const float *)up_b_c + first_x : nullptr;
            auto gate_b = gate_b_c ? (const float *)gate_b_c + first_x : nullptr;
            mm.mul_mat_up_gate_NxM(ne00, (const char *)Aup + row_size_qx*first_x, (const char *)Agate + row_size_qx*first_x, row_size_qx,
                    up_b, gate_b, info, nrc_x, Ny, unary_op, limit, situ_beta, situ_beta_linear, aec_up, aec_gate, (int)first_x);
        }
        return true;
    }
    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
    first_x *= num_rows;
    nrc_x *= num_rows;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    auto up_b   = up_b_c   ? (const float *)up_b_c + first_x : nullptr;
    auto gate_b = gate_b_c ? (const float *)gate_b_c + first_x : nullptr;
    mm.mul_mat_up_gate_NxM(ne00, (const char *)Aup + row_size_qx*first_x, (const char *)Agate + row_size_qx*first_x, row_size_qx,
            up_b, gate_b, info, nrc_x, Ny, unary_op, limit, situ_beta, situ_beta_linear, aec_up, aec_gate, (int)first_x);
    return true;
}

#if defined __x86_64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny) {

    (void)Ny;

    switch (typeA) {
        case GGML_TYPE_F8_E4M3_KS:
        case GGML_TYPE_F8_E4M3_B128:
            return iqk_set_kernels_f8(typeA, typeB, mm.funcs);
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_R16:
            return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
#if defined(__AVX2__) && !defined(HAVE_FANCY_SIMD) && !defined(HAVE_VNNI256)
            if (typeA == GGML_TYPE_Q4_K_R4 || typeA == GGML_TYPE_Q5_K_R4 || typeA == GGML_TYPE_Q6_K_R4) {
                static const int mode = [] {
                    const char * v = std::getenv("GGML_PP_K45");
                    return v ? std::atoi(v) : 0;
                }();
                const int bit = (typeA == GGML_TYPE_Q4_K_R4) ? 1 : ((typeA == GGML_TYPE_Q5_K_R4) ? 2 : 4);
                if (Ny < 16 || !(mode & bit)) {
                    mm.func_multi = nullptr;
                    return iqk_set_kernels_kquants(ne00, typeA, typeB, mm.funcs, mm.func16, nullptr);
                }
            }
#endif
            return iqk_set_kernels_kquants(ne00, typeA, typeB, mm.funcs, mm.func16, &mm.func_multi);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
#if defined(__AVX2__) && !defined(HAVE_FANCY_SIMD) && !defined(HAVE_VNNI256)
            if (typeA == GGML_TYPE_IQ2_XXS_R4 || typeA == GGML_TYPE_IQ2_XS_R4 ||
                typeA == GGML_TYPE_IQ2_S_R4) {
                mm.func_multi_min_y = 4;
            } else if (typeA == GGML_TYPE_IQ3_XXS_R4) {
                // With halved-grid single-vpmaddwd, mul_mat_iq3_xxs_r4_q8_k<4..8> avoids transpose + 2.3 KB stack traffic
                // and beats mul_mat_iq3_xxs_r4_q8_k_multi up through m=8; crossover is at m=9.
                mm.func_multi_min_y = 9;
            }
#endif
            return iqk_set_kernels_iquants(ne00, typeA, typeB, mm.funcs, mm.func16, &mm.func_multi);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ4_NT:
        case GGML_TYPE_IQ3_NT:
        case GGML_TYPE_Q8_K128_R16:
            return iqk_set_kernels_nt(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_R8:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R16:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, mm.funcs, mm.func16, &mm.func_multi);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_Q1_0_G128:
        case GGML_TYPE_Q1_0_G128_R8:
        case GGML_TYPE_PQ2_0_R8:
        case GGML_TYPE_PTQ1_0_R8:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, mm.funcs, mm.func16);

        default:
            return false;
    }

    return false;
}

} // namespace


#else   // __aarch64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& m, int /*Ny*/) {

    switch (typeA) {
        case GGML_TYPE_F8_E4M3_KS:
        case GGML_TYPE_F8_E4M3_B128:
            return iqk_set_kernels_f8(typeA, typeB, m.funcs);
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return iqk_set_kernels_float(ne00, typeA, typeB, m.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
            return iqk_set_kernels_kquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_set_kernels_iquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_R8:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_Q1_0_G128:
        case GGML_TYPE_Q1_0_G128_R8:
        case GGML_TYPE_PQ2_0_R8:
        case GGML_TYPE_PTQ1_0_R8:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        //case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, m.funcs, m.func16);
        default:
            return false;
    }

}

}

#endif // __aarch64__

namespace {

// TODO: these swiglu_oai constants shouldn't be hard coded
constexpr float k_swiglu_oai_alpha = 1.702f;
constexpr float k_swiglu_oai_limit = 7.f;

void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto max = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xc = v_clamp_max(_mm512_loadu_ps(x + i), max);
//            _mm512_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        auto max = _mm256_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm256_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 7 < n; i += 8) {
//            auto xc = v_clamp_max(_mm256_loadu_ps(x + i), max);
//            _mm256_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
    for (int i = 0; i < n; ++i) {
        auto xi = std::min(x[i], k_swiglu_oai_limit);
        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
    }
}

void MulMat::clamp_oai(int n, float * x) {
    for (int i = 0; i < n; ++i) x[i] = 1.f + std::max(std::min(x[i], k_swiglu_oai_limit), -k_swiglu_oai_limit);
}

#if defined(__ARM_NEON) && defined(__aarch64__)
// Every element goes through the vector path; a shorter tail is zero-padded and computed by that same path
// (see the x86 versions below).
#define IQK_ACT_VEC(EXPR) \
    for (; i + 3 < n; i += 4) { float32x4_t v = vld1q_f32(x + i); vst1q_f32(y + i, EXPR); } \
    if (i < n) { \
        float t_[4] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { float32x4_t v = vld1q_f32(t_); vst1q_f32(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    int i = 0;
    auto c1 = vdupq_n_f32(GELU_COEF_A);
    auto c2 = vdupq_n_f32(2.f*SQRT_2_OVER_PI);
    IQK_ACT_VEC(v_gelu(v, c1, c2))
}
void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
    IQK_ACT_VEC(v_silu(v))
}
void MulMat::situ(int n, const float * x, float * y, float beta) {
    int i = 0;
    IQK_ACT_VEC(v_situ(v, beta))
}
void MulMat::situ_up(int n, const float * x, float * y, float beta) {
    if (beta <= 0.0f) {
        if (x != y) memcpy(y, x, n*sizeof(float));
        return;
    }
    int i = 0;
    IQK_ACT_VEC(v_situ_up(v, beta))
}
#undef IQK_ACT_VEC
void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}
#endif

#if defined(__AVX2__) && defined(__FMA__)

// Every element goes through the widest vector path; a shorter tail is zero-padded and computed by that same
// path. With narrower vectors or scalar libm for the tail, a value depended on its position in the row range of
// the call, i.e. on the thread partition of the fused up/gate kernels.
#if defined __AVX512F__ && defined __AVX512DQ__
#define IQK_ACT_VEC(EXPR) \
    for (; i + 15 < n; i += 16) { __m512 v = _mm512_loadu_ps(x + i); _mm512_storeu_ps(y + i, EXPR); } \
    if (i < n) { \
        float t_[16] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { __m512 v = _mm512_loadu_ps(t_); _mm512_storeu_ps(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
#define IQK_ACT_SET1 _mm512_set1_ps
#else
#define IQK_ACT_VEC(EXPR) \
    for (; i + 7 < n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); _mm256_storeu_ps(y + i, EXPR); } \
    if (i < n) { \
        float t_[8] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { __m256 v = _mm256_loadu_ps(t_); _mm256_storeu_ps(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
#define IQK_ACT_SET1 _mm256_set1_ps
#endif

void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    int i = 0;
    const auto c1 = IQK_ACT_SET1(GELU_COEF_A);
    const auto c2 = IQK_ACT_SET1(2.f*SQRT_2_OVER_PI);
    IQK_ACT_VEC(v_gelu(v, c1, c2))
}

//void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto limit = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xi = _mm512_loadu_ps(x + i);
//            auto mask = _mm512_cmp
//
//        }
//        __m512 c1 = _mm512_set1_ps(GELU_COEF_A);
//        __m512 c2 = _mm512_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 15 < n; i += 16) _mm512_storeu_ps(y + i, v_gelu(_mm512_loadu_ps(x + i), c1, c2));
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        __m256 c1 = _mm256_set1_ps(GELU_COEF_A);
//        __m256 c2 = _mm256_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_gelu(_mm256_loadu_ps(x + i), c1, c2));
//
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
//}


void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
    IQK_ACT_VEC(v_silu(v))
}
void MulMat::situ(int n, const float * x, float * y, float beta) {
    int i = 0;
    IQK_ACT_VEC(v_situ(v, beta))
}
void MulMat::situ_up(int n, const float * x, float * y, float beta) {
    if (beta <= 0.0f) {
        if (x != y) memcpy(y, x, n*sizeof(float));
        return;
    }
    int i = 0;
    IQK_ACT_VEC(v_situ_up(v, beta))
}
#undef IQK_ACT_VEC
#undef IQK_ACT_SET1

void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}

#endif
} // namespace

namespace {
void iqk_topk_moe(int n_experts, int n_experts_used, const float * logits,
        float * weights, int32_t * ids, void * work) {

    if (work) {
        auto sorted = (std::pair<float, int> *)work;
        for (int j = 0; j < n_experts; ++j) sorted[j] = {logits[j], j};

        std::partial_sort(sorted, sorted + n_experts_used, sorted + n_experts, std::greater<std::pair<float,int>>{});

        float max = sorted[0].first;
        float sum = 0;
        for (int j = 0; j < n_experts; ++j) {
            float p = expf(sorted[j].first - max);
            weights[j] = p;
            ids[j] = sorted[j].second;
            sum += p;
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts; ++j) weights[j] *= norm;
    } else {
        for (int j = 0; j < n_experts; ++j) ids[j] = j;

        std::partial_sort(ids, ids + n_experts_used, ids + n_experts,
                [logits] (int i1, int i2) {
                    return logits[i1] > logits[i2];
                });

        float max = logits[ids[0]];
        float sum = 0;
        for (int j = 0; j < n_experts_used; ++j) {
            float p = expf(logits[ids[j]] - max);
            weights[j] = p;
            sum += p;
        }
        for (int j = n_experts_used; j < n_experts; ++j) {
            sum += expf(logits[ids[j]] - max);
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts_used; ++j) weights[j] *= norm;
    }
}
}

void iqk_topk_moe(int n_experts, int n_experts_used, int nrows, const float * logits,
        float * weights, int32_t * ids, int ith, int nth) {

    // Opt-in arXiv:2610.22454 Salience-Protected Prefill-Only Dynamic Expert Reduction (default 0 = OFF)
    static const int pp_ser_k = []() {
        const char * e = std::getenv("GGML_PP_SER_K");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    static const int pp_ser_protect = []() {
        const char * e = std::getenv("GGML_PP_SER_PROTECT");
        int v = (e != nullptr) ? std::atoi(e) : 16;
        return v >= 0 ? v : 16;
    }();
    static const float pp_ser_min_mass = []() {
        const char * e = std::getenv("GGML_PP_SER_MIN_MASS");
        return (e != nullptr) ? (float)std::atof(e) : 0.60f;
    }();

    const bool do_pp_ser = (pp_ser_k > 0 && pp_ser_k < n_experts_used && nrows >= 32);

    int npt = (nrows + nth - 1)/nth;
    int first = ith*npt;
    int last  = std::min(nrows, first + npt);
    for (int row = first; row < last; ++row) {
        auto row_logits  = logits  + row*n_experts;
        auto row_weights = weights + row*n_experts_used;
        auto row_ids     = ids     + row*n_experts;
        iqk_topk_moe(n_experts, n_experts_used, row_logits, row_weights, row_ids, nullptr);
        if (do_pp_ser && row >= pp_ser_protect && row < nrows - pp_ser_protect) {
            float sum_all = 0.0f, sum_kept = 0.0f;
            for (int j = 0; j < n_experts_used; ++j) {
                sum_all += row_weights[j];
                if (j < pp_ser_k) sum_kept += row_weights[j];
            }
            if (sum_all > 0.0f && sum_kept >= pp_ser_min_mass * sum_all) {
                const float scale = sum_all / sum_kept;
                for (int j = 0; j < pp_ser_k; ++j) row_weights[j] *= scale;
                for (int j = pp_ser_k; j < n_experts_used; ++j) {
                    row_weights[j] = 0.0f;
                    row_ids[j]     = -1;
                }
            }
        }
    }
}

#ifdef GGML_IQK_FLASH_ATTENTION

static inline bool iqk_fa_shape_supported(int Dk, int Dv) {
    return (Dk == 576 && Dv == 512) ||
           (Dk == 512 && Dv == 512) ||
           (Dk == 320 && Dv == 256) ||
           (Dk == 192 && Dv == 128) ||
           (Dk == 192 && Dv == 192) ||
           (Dk == 256 && Dv == 256) ||
           (Dk == 128 && Dv == 128) ||
           (Dk ==  96 && Dv ==  96) ||
           (Dk ==  64 && Dv ==  64);
}

static const ggml_fp16_t iqk_fp16_neg_inf = 0xfc00; // -INFINITY in IEEE-754 half

void * iqk_repack_k(int int_type_k, int nek0, int nek1, int nek2, int nek3, long nbk1, long nbk2, long nbk3,
        const void * data, void * work, int ith, int nth, int& repacked_type, uint64_t& row_size) {
    repacked_type = int_type_k;
    auto type_k = ggml_type(int_type_k);
    if (type_k != GGML_TYPE_Q8_0 || nek0%QK8_0 != 0) return work;
    int nrows = nek1*nek2*nek3;
    if (nrows%8 != 0) return work;
    repacked_type = int(GGML_TYPE_Q8_0_R8);
    row_size = ggml_row_size(GGML_TYPE_Q8_0, nek0);
    void * result = (char *)work + nrows*row_size;
    int npt = 8*((nrows/8 + nth - 1)/nth);
    int first = npt*ith;
    if (first >= nrows) return result;
    int last = std::min(first + npt, nrows);
    const block_q8_0 * x8[8];
    auto y = (block_q8_0_r8 *)((char *)work + first*row_size);
    int nblock = nek0/QK8_0;
#ifdef __ARM_NEON
    int8x16x2_t m0, m1, m2, m3;
#endif
    for (int row = first; row < last; row += 8) {
        int ik3 = row/(nek1*nek2);
        int ik2 = (row - ik3*nek1*nek2)/nek1;
        int ik1 = row - ik3*nek1*nek2 - ik2*nek1;
        auto this_data = (const char *)data + ik1*nbk1 + ik2*nbk2 + ik3*nbk3;
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)(this_data + k*nbk1);
        for (int ib = 0; ib < nblock; ++ib) {
            for (int k = 0; k < 8; ++k) y[ib].d[k] = x8[k][ib].d;
#ifdef __AVX2__
            auto m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs), _mm_loadu_si128((const __m128i *)x8[0][ib].qs));
            auto m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs), _mm_loadu_si128((const __m128i *)x8[1][ib].qs));
            auto m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs), _mm_loadu_si128((const __m128i *)x8[2][ib].qs));
            auto m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs), _mm_loadu_si128((const __m128i *)x8[3][ib].qs));
            auto t0 = _mm256_unpacklo_epi32(m0, m1);
            auto t1 = _mm256_unpacklo_epi32(m2, m3);
            auto t2 = _mm256_unpackhi_epi32(m0, m1);
            auto t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 0, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 1, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 2, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 3, m3);
            m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[0][ib].qs+1));
            m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[1][ib].qs+1));
            m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[2][ib].qs+1));
            m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[3][ib].qs+1));
            t0 = _mm256_unpacklo_epi32(m0, m1);
            t1 = _mm256_unpacklo_epi32(m2, m3);
            t2 = _mm256_unpackhi_epi32(m0, m1);
            t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 4, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 5, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 6, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 7, m3);
#elif defined __ARM_NEON
            for (int l = 0; l < 2; ++l) {
                m0.val[0] = vld1q_s8(x8[0][ib].qs+16*l); m0.val[1] = vld1q_s8(x8[4][ib].qs+16*l);
                m1.val[0] = vld1q_s8(x8[1][ib].qs+16*l); m1.val[1] = vld1q_s8(x8[5][ib].qs+16*l);
                m2.val[0] = vld1q_s8(x8[2][ib].qs+16*l); m2.val[1] = vld1q_s8(x8[6][ib].qs+16*l);
                m3.val[0] = vld1q_s8(x8[3][ib].qs+16*l); m3.val[1] = vld1q_s8(x8[7][ib].qs+16*l);
                auto row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[0]), vreinterpretq_s32_s8(m1.val[0]));
                auto row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[0]), vreinterpretq_s32_s8(m3.val[0]));
                m0.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[1]), vreinterpretq_s32_s8(m1.val[1]));
                row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[1]), vreinterpretq_s32_s8(m3.val[1]));
                m0.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                vst1q_s8_x2(y[ib].qs +  0 + 128*l, m0);
                vst1q_s8_x2(y[ib].qs + 32 + 128*l, m1);
                vst1q_s8_x2(y[ib].qs + 64 + 128*l, m2);
                vst1q_s8_x2(y[ib].qs + 96 + 128*l, m3);
            }
#else
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 8; ++k) for (int i = 0; i < 4; ++i) {
                    y[ib].qs[32*l+4*k+i+  0] = x8[k][ib].qs[i+4*l+ 0];
                    y[ib].qs[32*l+4*k+i+128] = x8[k][ib].qs[i+4*l+16];
                }
            }
#endif
        }
        y += nblock;
    }
    return result;
}

#include "iqk_flash_impl.h"
#include "fa/iqk_fa_templates.h"

namespace {
bool iqk_flash_attn_impl_nomask(int int_type_k, int int_type_v,
        int Dk, int Dv, int nq1, int nk1,
        int stride_q, int stride_k, int stride_v, int stride_qkv,
        const float * q, const void * k, const void * v,
        const float * sinksf, int sink_stride,
        float scale, float softcap, float * qkv,
        float * M, float * S, IQKRelBias * bias) {
    static thread_local std::vector<ggml_fp16_t> zero_mask;
    static thread_local std::vector<ggml_fp16_t> mask_pad;
    static thread_local std::vector<char> kv_pad;
    static thread_local int last_mask_nk1 = -1;

    const void * mask = nullptr;
    if (nk1%32 == 0) {
        const int n = std::max(nk1, 256);
        if ((int)zero_mask.size() < n) zero_mask.assign(n, 0);
        mask = zero_mask.data();
    } else {
        if (int_type_k < 0 || int_type_k >= GGML_TYPE_COUNT ||
            int_type_v < 0 || int_type_v >= GGML_TYPE_COUNT) return false;
        const auto type_k = ggml_type(int_type_k);
        const auto type_v = ggml_type(int_type_v);
        if (type_k == GGML_TYPE_Q8_0_R8 || type_v == GGML_TYPE_Q8_0_R8) return false;
        const int bs_k = ggml_blck_size(type_k);
        const int bs_v = ggml_blck_size(type_v);
        if (bs_k <= 0 || bs_v <= 0 || Dk%bs_k != 0 || Dv%bs_v != 0) return false;

        const int nk_pad = 32*((nk1 + 31)/32);
        const size_t row_k = ggml_row_size(type_k, Dk);
        const size_t row_v = ggml_row_size(type_v, Dv);
        kv_pad.resize(nk_pad*row_k + nk_pad*row_v + 127);
        auto kp = (char *)(((uintptr_t)kv_pad.data() + 63) & ~(uintptr_t)63);
        auto vp = (char *)(((uintptr_t)(kp + nk_pad*row_k) + 63) & ~(uintptr_t)63);
        if (stride_k == (int)row_k) {
            std::memcpy(kp, k, (size_t)nk1*row_k);
        } else {
            for (int i = 0; i < nk1; ++i) {
                std::memcpy(kp + i*row_k, (const char *)k + i*stride_k, row_k);
            }
        }
        if (stride_v == (int)row_v) {
            std::memcpy(vp, v, (size_t)nk1*row_v);
        } else {
            for (int i = 0; i < nk1; ++i) {
                std::memcpy(vp + i*row_v, (const char *)v + i*stride_v, row_v);
            }
        }
        std::memset(kp + nk1*row_k, 0, (nk_pad - nk1)*row_k);
        std::memset(vp + nk1*row_v, 0, (nk_pad - nk1)*row_v);
        if (last_mask_nk1 != nk1) {
            mask_pad.resize(nk_pad);
            std::memset(mask_pad.data(), 0, (size_t)nk1*sizeof(ggml_fp16_t));
            std::fill(mask_pad.begin() + nk1, mask_pad.end(), iqk_fp16_neg_inf);
            last_mask_nk1 = nk1;
        }
        k = kp;
        v = vp;
        nk1 = nk_pad;
        stride_k = (int)row_k;
        stride_v = (int)row_v;
        mask = mask_pad.data();
    }

    return iqk_flash_attn_impl(int_type_k, int_type_v, Dk, Dv, nq1, nk1,
            stride_q, stride_k, stride_v, 0, stride_qkv,
            q, k, v, mask, sinksf, sink_stride, scale, softcap, qkv, M, S, bias);
}
}

bool iqk_flash_attn_impl(int int_type_k,         // type of k
                         int int_type_v,         // type of v
                         int Dk,                 // K head size
                         int Dv,                 // V head size
                         int nq1,                // number of columns in q
                         int nk1,                // number of rows in k
                         int stride_q,           // distance between q columns in bytes
                         int stride_k,           // distance between k rows in bytes
                         int stride_v,           // distance between v rows in bytes
                         int stride_m,           // distance between mask rows (in bytes
                         int stride_qkv,         // distance between rows in mask (in bytes)
                         const float * q,        // q matrix.
                         const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                         const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                         const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                         const float * sinksf,   // mask. If not null, assumed to be fp16. nq x nk elements
                         int      sink_stride,   // stride between sinks (used if sinksf is not null)
                         float         scale,    // scale applied before softmax
                         float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                         float       * qkv,      // v*softmax(scale*(k*q))
                         float * M, float * S, IQKRelBias * bias) {

    if (nk1 <= 0) return false;
    if (!iqk_fa_shape_supported(Dk, Dv)) return false;

    if (bias && bias->rs) {
        if (!mask || nk1%32 != 0 || Dk != 128 || Dv != 128) return false;
        return iqk_fa_128_128_bias(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S, bias);
    }

    if (mask && nk1%32 != 0) return false;

    if (!mask) {
        return iqk_flash_attn_impl_nomask(int_type_k, int_type_v, Dk, Dv, nq1, nk1,
                stride_q, stride_k, stride_v, stride_qkv, q, k, v,
                sinksf, sink_stride, scale, softcap, qkv, M, S, bias);
    }

    if (Dk == 576 && Dv == 512) {
        return iqk_fa_576_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }
    if (Dk == 512 && Dv == 512) {
        return iqk_fa_512_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }
    if (Dk == 320 && Dv == 256) {
        return iqk_fa_320_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 192 && Dv == 128) {
        return iqk_fa_192_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 192 && Dv == 192) {
        return iqk_fa_192_192(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 256 && Dv == 256) {
        return iqk_fa_256_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 128 && Dv == 128) {
        return iqk_fa_128_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 96 && Dv == 96) {
        return iqk_fa_96_96(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 64 && Dv == 64) {
        return iqk_fa_64_64(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    return false;
}
#endif

namespace {
#ifdef __ARM_NEON
template <int head_dim>
void iqk_fused_delta_net_neon_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;

    static_assert(head_dim % 4 == 0);

    const float scale = 1.0f / sqrtf((float) head_dim);

    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];

    float32x4x4_t vs4[4];

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride    = head_dim;
        const int g_batch_offset      = batch_idx * n_tokens * n_heads;
        const int state_head_offset   = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset     = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride    = head_dim * n_heads;

        float * state = state_out + state_head_offset;
        if (state_out != state_in) {
            for (int i = 0; i < head_dim * head_dim; ++i) {
                state[i] = state_in[state_head_offset + i];
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            float kq_sum    = 0.0f;
            auto vqksum = vdupq_n_f32(0.0f);
            for (int i = 0; i < head_dim; i += 4) {
                auto vq = vld1q_f32(q_t + i);
                auto vk = vld1q_f32(k_t + i);
                vqksum = vfmaq_f32(vqksum, vq, vk);
            }
            kq_sum = vaddvq_f32(vqksum);

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

            auto vd = vdupq_n_f32(decay);
            auto vmin = vdupq_n_f32(-1e6f);
            auto vmax = vdupq_n_f32( 1e6f);
            for (int col = 0; col < head_dim; col += 4) {
                auto vk = vld1q_f32(k_t + col);
                for (int row = 0; row < head_dim; row += 16) {
                    for (int k = 0; k < 4; ++k) {
                        vs4[k] = vld1q_f32_x4(state + (col + k)*head_dim + row);
                        for (int j = 0; j < 4; ++j) vs4[k].val[j] = vmulq_f32(vs4[k].val[j], vd);
                    }
                    auto vn = vld1q_f32_x4(v_new_buf + row);
                    for (int j = 0; j < 4; ++j) {
                        vs4[0].val[j] = vfmaq_laneq_f32(vs4[0].val[j], vn.val[j], vk, 0);
                        vs4[1].val[j] = vfmaq_laneq_f32(vs4[1].val[j], vn.val[j], vk, 1);
                        vs4[2].val[j] = vfmaq_laneq_f32(vs4[2].val[j], vn.val[j], vk, 2);
                        vs4[3].val[j] = vfmaq_laneq_f32(vs4[3].val[j], vn.val[j], vk, 3);
                    }
                    for (int k = 0; k < 4; ++k) {
                        for (int j = 0; j < 4; ++j) {
                            vs4[k].val[j] = vmaxq_f32(vminq_f32(vs4[k].val[j], vmax), vmin);
                        }
                        vst1q_f32_x4(state + (col + k)*head_dim + row, vs4[k]);
                    }
                }
            }

            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
        }
    }
}
#endif
#if defined __AVX2__ && !defined __AVX512F__
// L1-stripped (kRows = 16 -> 8 KiB tile, 2 ways of 32 KiB 8-way L1D, zero 512B set conflicts, 14 YMM -> zero spills)
// + next-token-fused single-pass AVX2 DeltaNet + optional non-temporal stores on saved_steps.
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_avx2_fused(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    constexpr int kRows = 16;
    static_assert(head_dim % kRows == 0);
    const int total_heads = n_heads * n_seqs;
    const float scale = 1.0f / sqrtf((float) head_dim);

    static int g_nt_stream = -1;
    if (g_nt_stream < 0) {
        const char * e = std::getenv("GGML_DN_NT_STREAM");
        g_nt_stream = (e != nullptr) ? std::atoi(e) : 1;
    }
    const bool nt_stream = (g_nt_stream != 0);
    bool did_nt = false;

    const bool use_dyn_heads = (iqk_dn_dyn_head_enabled() != 0 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && total_heads >= nth * 2);
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = std::min(total_heads, h_start + heads_per_thread);

    alignas(64) float S[head_dim * kRows];
    float beta_stack[64], decay_stack[64], attn_stack[64];
    std::vector<float> beta_vec, decay_vec, attn_vec;
    float * beta_p  = beta_stack;
    float * decay_p = decay_stack;
    float * attn_p  = attn_stack;
    if (n_tokens > 64) {
        beta_vec.resize(n_tokens);
        decay_vec.resize(n_tokens);
        attn_vec.resize(n_tokens);
        beta_p  = beta_vec.data();
        decay_p = decay_vec.data();
        attn_p  = attn_vec.data();
    }

    int h_static = h_start;
    for (;;) {
        int h_idx;
        if (use_dyn_heads) {
            h_idx = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
            if (h_idx >= total_heads) break;
        } else {
            if (h_static >= h_end) break;
            h_idx = h_static++;
        }
        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const int qkv_head_offset_kq = batch_idx * (head_dim * n_tokens * n_heads / gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride   = head_dim;
        const int g_batch_offset     = batch_idx * n_tokens * n_heads;
        const int state_head_offset  = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset    = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride   = head_dim * n_heads;

        if (n_tokens <= 0) {
            if (state_out != state_in) {
                std::memcpy(state_out + state_head_offset, state_in + state_head_offset, head_dim * head_dim * sizeof(float));
            }
            continue;
        }

        // Precompute per-token scalars ONCE per head (shared across all 8 row stripes)
        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            __m256 vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
            }
            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];
            beta_p[t]  = 1.0f / (1.0f + expf(-beta_raw));
            decay_p[t] = expf(fminf(g_val, 50.0f));
            attn_p[t]  = hsum_float_8(vqksum) * scale;
        }

        const __m256 vmin = _mm256_set1_ps(-1e6f);
        const __m256 vmax = _mm256_set1_ps( 1e6f);

        for (int r0 = 0; r0 < head_dim; r0 += kRows) {
            const float * q0    = q_data + qkv_head_offset_kq;
            const float * k0    = k_data + qkv_head_offset_kq;
            const float * st_in = state_in + state_head_offset + r0;

            __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
            __m256 ov0 = _mm256_setzero_ps(), ov1 = _mm256_setzero_ps();
            for (int col = 0; col < head_dim; ++col) {
                const float * sr = st_in + col * head_dim;
                __m256 s0 = _mm256_loadu_ps(sr);
                __m256 s1 = _mm256_loadu_ps(sr + 8);
                _mm256_store_ps(S + col * kRows,     s0);
                _mm256_store_ps(S + col * kRows + 8, s1);
                __m256 vk = _mm256_set1_ps(k0[col]);
                __m256 vq = _mm256_set1_ps(q0[col]);
                vp0 = _mm256_fmadd_ps(s0, vk, vp0);
                vp1 = _mm256_fmadd_ps(s1, vk, vp1);
                ov0 = _mm256_fmadd_ps(s0, vq, ov0);
                ov1 = _mm256_fmadd_ps(s1, vq, ov1);
            }

            for (int t = 0; t < n_tokens; ++t) {
                const float beta_val   = beta_p[t];
                const float decay      = decay_p[t];
                const float attn_score = attn_p[t];
                const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1 + r0;
                float * out_t     = out_data + out_head_offset + t * out_token_stride + r0;

                __m256 c_beta  = _mm256_set1_ps(beta_val);
                __m256 c_decay = _mm256_set1_ps(decay);
                __m256 c_scale = _mm256_set1_ps(scale);
                __m256 c_attn  = _mm256_set1_ps(attn_score);

                __m256 vn0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t),     c_beta), _mm256_mul_ps(_mm256_mul_ps(vp0, c_beta), c_decay));
                __m256 vn1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + 8), c_beta), _mm256_mul_ps(_mm256_mul_ps(vp1, c_beta), c_decay));
                _mm256_storeu_ps(out_t,     _mm256_fmadd_ps(vn0, c_attn, _mm256_mul_ps(_mm256_mul_ps(ov0, c_decay), c_scale)));
                _mm256_storeu_ps(out_t + 8, _mm256_fmadd_ps(vn1, c_attn, _mm256_mul_ps(_mm256_mul_ps(ov1, c_decay), c_scale)));

                const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
                __m256 vd = _mm256_set1_ps(decay);

                if (t + 1 < n_tokens) {
                    const float * q_next = q_data + qkv_head_offset_kq + (t + 1) * qkv_token_stride;
                    const float * k_next = k_data + qkv_head_offset_kq + (t + 1) * qkv_token_stride;
                    vp0 = _mm256_setzero_ps(); vp1 = _mm256_setzero_ps();
                    ov0 = _mm256_setzero_ps(); ov1 = _mm256_setzero_ps();
                    if (saved_steps) {
                        const bool saved_bf16 = (state_step_stride < 0);
                        const int  step_stride = saved_bf16 ? -state_step_stride : state_step_stride;
                        if (saved_bf16) {
                            uint16_t * sv_base = (uint16_t *)saved_steps + state_head_offset + (size_t)t * step_stride + r0;
                            const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
                            const __m256i v1    = _mm256_set1_epi32(1);
                            if (nt_stream && (((uintptr_t)sv_base & 31u) == 0)) {
                                did_nt = true;
                                for (int col = 0; col < head_dim; ++col) {
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 s0 = _mm256_load_ps(S + col * kRows);
                                    __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                                    s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                                    s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                                    _mm256_store_ps(S + col * kRows,     s0);
                                    _mm256_store_ps(S + col * kRows + 8, s1);
                                    __m256i i0 = _mm256_castps_si256(s0);
                                    __m256i i1 = _mm256_castps_si256(s1);
                                    __m256i r0_v = _mm256_add_epi32(_mm256_add_epi32(i0, v7fff), _mm256_and_si256(_mm256_srli_epi32(i0, 16), v1));
                                    __m256i r1_v = _mm256_add_epi32(_mm256_add_epi32(i1, v7fff), _mm256_and_si256(_mm256_srli_epi32(i1, 16), v1));
                                    __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(r0_v, 16), _mm256_srli_epi32(r1_v, 16)), 0xD8);
                                    _mm256_stream_si256((__m256i *)(sv_base + col * head_dim), pk);
                                    __m256 vkn = _mm256_set1_ps(k_next[col]);
                                    __m256 vqn = _mm256_set1_ps(q_next[col]);
                                    vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                                    vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                                    ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                                    ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
                                }
                            } else {
                                for (int col = 0; col < head_dim; ++col) {
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 s0 = _mm256_load_ps(S + col * kRows);
                                    __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                                    s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                                    s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                                    _mm256_store_ps(S + col * kRows,     s0);
                                    _mm256_store_ps(S + col * kRows + 8, s1);
                                    __m256i i0 = _mm256_castps_si256(s0);
                                    __m256i i1 = _mm256_castps_si256(s1);
                                    __m256i r0_v = _mm256_add_epi32(_mm256_add_epi32(i0, v7fff), _mm256_and_si256(_mm256_srli_epi32(i0, 16), v1));
                                    __m256i r1_v = _mm256_add_epi32(_mm256_add_epi32(i1, v7fff), _mm256_and_si256(_mm256_srli_epi32(i1, 16), v1));
                                    __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(r0_v, 16), _mm256_srli_epi32(r1_v, 16)), 0xD8);
                                    _mm256_storeu_si256((__m256i *)(sv_base + col * head_dim), pk);
                                    __m256 vkn = _mm256_set1_ps(k_next[col]);
                                    __m256 vqn = _mm256_set1_ps(q_next[col]);
                                    vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                                    vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                                    ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                                    ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
                                }
                            }
                        } else {
                            float * sv_base = saved_steps + state_head_offset + (size_t)t * step_stride + r0;
                            if (nt_stream && (((uintptr_t)sv_base & 31u) == 0)) {
                                did_nt = true;
                                for (int col = 0; col < head_dim; ++col) {
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 s0 = _mm256_load_ps(S + col * kRows);
                                    __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                                    s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                                    s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                                    _mm256_store_ps(S + col * kRows,     s0);
                                    _mm256_store_ps(S + col * kRows + 8, s1);
                                    float * sv = sv_base + col * head_dim;
                                    _mm256_stream_ps(sv,     s0);
                                    _mm256_stream_ps(sv + 8, s1);
                                    __m256 vkn = _mm256_set1_ps(k_next[col]);
                                    __m256 vqn = _mm256_set1_ps(q_next[col]);
                                    vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                                    vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                                    ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                                    ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
                                }
                            } else {
                                for (int col = 0; col < head_dim; ++col) {
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 s0 = _mm256_load_ps(S + col * kRows);
                                    __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                                    s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                                    s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                                    _mm256_store_ps(S + col * kRows,     s0);
                                    _mm256_store_ps(S + col * kRows + 8, s1);
                                    float * sv = sv_base + col * head_dim;
                                    _mm256_storeu_ps(sv,     s0);
                                    _mm256_storeu_ps(sv + 8, s1);
                                    __m256 vkn = _mm256_set1_ps(k_next[col]);
                                    __m256 vqn = _mm256_set1_ps(q_next[col]);
                                    vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                                    vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                                    ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                                    ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
                                }
                            }
                        }
                    } else {
                        for (int col = 0; col < head_dim; ++col) {
                            __m256 vk = _mm256_set1_ps(k_t[col]);
                            __m256 s0 = _mm256_load_ps(S + col * kRows);
                            __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                            s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                            s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                            _mm256_store_ps(S + col * kRows,     s0);
                            _mm256_store_ps(S + col * kRows + 8, s1);
                            __m256 vkn = _mm256_set1_ps(k_next[col]);
                            __m256 vqn = _mm256_set1_ps(q_next[col]);
                            vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                            vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                            ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                            ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
                        }
                    }
                } else {
                    float * st_out = state_out + state_head_offset + r0;
                    for (int col = 0; col < head_dim; ++col) {
                        __m256 vk = _mm256_set1_ps(k_t[col]);
                        __m256 s0 = _mm256_load_ps(S + col * kRows);
                        __m256 s1 = _mm256_load_ps(S + col * kRows + 8);
                        s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd))));
                        s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd))));
                        float * sr = st_out + col * head_dim;
                        _mm256_storeu_ps(sr,     s0);
                        _mm256_storeu_ps(sr + 8, s1);
                    }
                }
            }
        }
    }

    if (did_nt) {
        _mm_sfence();
    }
}

// Prompt processing fallback when total_heads % nth != 0: split over (head, block of kRows state rows).
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_rows(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int ith, int nth) {
    constexpr int kRows = 32;
    static_assert(head_dim % kRows == 0);
    constexpr int nblock = head_dim/kRows;
    const int ntask = n_heads * n_seqs * nblock;
    const int tasks_per_thread = (ntask + nth - 1)/nth;
    const int first = ith*tasks_per_thread;
    const int last  = std::min(ntask, first + tasks_per_thread);

    const float scale = 1.0f / sqrtf((float) head_dim);

    float S[head_dim*kRows];
    float v_new_buf[kRows];
    float v_prime[kRows], out_val[kRows];

    for (int task = first; task < last; ++task) {
        const int h_idx = task / nblock;
        const int r0    = (task % nblock) * kRows;
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride = head_dim;
        const int g_batch_offset   = batch_idx * n_tokens * n_heads;
        const int state_head_offset = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset  = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim + r0;
        const int out_token_stride = head_dim * n_heads;

        for (int col = 0; col < head_dim; ++col) {
            std::memcpy(S + col*kRows, state_in + state_head_offset + col*head_dim + r0, kRows*sizeof(float));
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1 + r0;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            auto vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                auto vq = _mm256_loadu_ps(q_t + i);
                auto vk = _mm256_loadu_ps(k_t + i);
                vqksum = _mm256_fmadd_ps(vk, vq, vqksum);
            }
            const float kq_sum = hsum_float_8(vqksum);

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

            std::memset(v_prime, 0, kRows*sizeof(float));
            std::memset(out_val, 0, kRows*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < kRows; ++row) {
                    const float s = S[row + col * kRows];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < kRows; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm256_set1_ps(k_t[col]);
                for (int row = 0; row < kRows; row += 8) {
                    auto vs = _mm256_loadu_ps(S + col * kRows + row);
                    auto vn = _mm256_loadu_ps(v_new_buf + row);
                    vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                    auto mask_l = _mm256_cmp_ps(vs, vmin, _CMP_LT_OQ);
                    auto mask_u = _mm256_cmp_ps(vs, vmax, _CMP_GT_OQ);
                    vs = _mm256_or_ps(_mm256_and_ps(mask_l, vmin), _mm256_andnot_ps(mask_l, vs));
                    vs = _mm256_or_ps(_mm256_and_ps(mask_u, vmax), _mm256_andnot_ps(mask_u, vs));
                    _mm256_storeu_ps(S + col * kRows + row, vs);
                }
            }
        }

        for (int col = 0; col < head_dim; ++col) {
            std::memcpy(state_out + state_head_offset + col*head_dim + r0, S + col*kRows, kRows*sizeof(float));
        }
    }
}

// ============================================================================
// DeltaLog (arXiv:2608.15533): Deferred Rank-1 Materialization for Gated DeltaNet
// Keeps S_base read-only across speculative decode rounds and stores only compact
// rank-1 updates (decay, k, vn) per head (~24 KiB/head in L1D). Rollback on draft
// rejection is a single integer decrement (0 bytes copied, 100% FP32 exact).
// ============================================================================
static inline int iqk_deltalog_cap_pad(int cap) {
    return (cap + 15) & ~15;
}

static inline size_t iqk_deltalog_head_bytes(int head_dim, int cap) {
    const int cp = iqk_deltalog_cap_pad(cap);
    return (size_t)(cp + 2 * cap * head_dim) * sizeof(float);
}

static inline void iqk_deltalog_head_ptrs(void * buf, int h, int head_dim, int cap,
        float ** decay_out, float ** k_out, float ** vn_out) {
    const int cp = iqk_deltalog_cap_pad(cap);
    const size_t hb = iqk_deltalog_head_bytes(head_dim, cap);
    float * base = (float *)((char *)buf + IQK_DELTALOG_HDR_BYTES + (size_t)h * hb);
    *decay_out = base;
    *k_out     = base + cp;
    *vn_out    = base + cp + (size_t)cap * head_dim;
}

static constexpr int kDeltaLogMaxTokens = 128;
static constexpr int kDeltaLogMaxCap    = 256;

static inline void iqk_deltalog_flush_head_avx2(float * st_head, int head_dim, int L,
        const float * decay_log, const float * k_log, const float * vn_log) {
    if (L <= 0) return;
    float w[kDeltaLogMaxCap];
    float acc = 1.0f;
    for (int j = L - 1; j >= 0; --j) {
        w[j] = acc;
        acc *= decay_log[j];
    }
    const __m256 vA_L = _mm256_set1_ps(acc);
    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);
    __m256 vn_w[kDeltaLogMaxCap];
    for (int r0 = 0; r0 < head_dim; r0 += 8) {
        for (int j = 0; j < L; ++j) {
            vn_w[j] = _mm256_mul_ps(_mm256_set1_ps(w[j]), _mm256_loadu_ps(vn_log + (size_t)j * head_dim + r0));
        }
        float * st = st_head + r0;
        for (int col = 0; col < head_dim; ++col) {
            __m256 s = _mm256_mul_ps(_mm256_loadu_ps(st + col * head_dim), vA_L);
            for (int j = 0; j < L; ++j) {
                s = _mm256_fmadd_ps(vn_w[j], _mm256_set1_ps(k_log[(size_t)j * head_dim + col]), s);
            }
            s = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s));
            _mm256_storeu_ps(st + col * head_dim, s);
        }
    }
}

template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_deltalog_avx2(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, void * dlog_buf, int ith, int nth) {
    auto * hdr = (iqk_deltalog_hdr *) dlog_buf;
    const int total_heads = n_heads * n_seqs;
    const int cap = hdr->cap;
    const int L = hdr->len;
    const bool do_flush = (L > 0 && (L + n_tokens > cap || hdr->base_ptr != state_in));
    const int L_eff = do_flush ? 0 : L;
    const float scale = 1.0f / sqrtf((float) head_dim);

    const bool use_dyn_heads = (iqk_dn_dyn_head_enabled() != 0 && nth > 1 && g_iqk_tl_dyn_ctr != nullptr && total_heads >= nth * 2);
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = std::min(total_heads, h_start + heads_per_thread);

    alignas(32) static thread_local float base_sk[kDeltaLogMaxTokens][128];
    alignas(32) static thread_local float base_sq[kDeltaLogMaxTokens][128];
    alignas(32) float vp_buf[head_dim];
    alignas(32) float ov_buf[head_dim];
    float beta_p[kDeltaLogMaxTokens], decay_p[kDeltaLogMaxTokens], attn_p[kDeltaLogMaxTokens];
    const float * q_ptrs[kDeltaLogMaxTokens];
    const float * k_ptrs[kDeltaLogMaxTokens];
    float w[kDeltaLogMaxCap];

    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);

    int my_heads = 0;
    int h_static = h_start;
    for (;;) {
        int h_idx;
        if (use_dyn_heads) {
            h_idx = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
            if (h_idx >= total_heads) break;
        } else {
            if (h_static >= h_end) break;
            h_idx = h_static++;
        }
        ++my_heads;
        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const int qkv_head_offset_kq = batch_idx * (head_dim * n_tokens * n_heads / gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int g_batch_offset     = batch_idx * n_tokens * n_heads;
        const int state_head_offset  = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset    = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride   = head_dim * n_heads;

        float * decay_log = nullptr;
        float * k_log     = nullptr;
        float * vn_log    = nullptr;
        iqk_deltalog_head_ptrs(dlog_buf, head_idx, head_dim, cap, &decay_log, &k_log, &vn_log);

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * head_dim;
            const float * k_t = k_data + qkv_head_offset_kq + t * head_dim;
            q_ptrs[t] = q_t;
            k_ptrs[t] = k_t;
            __m256 vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
            }
            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];
            beta_p[t]  = 1.0f / (1.0f + expf(-beta_raw));
            decay_p[t] = expf(fminf(g_val, 50.0f));
            attn_p[t]  = hsum_float_8(vqksum) * scale;
        }

        // Compute log weights w[0..L-1] and cumulative decay A_L
        float A_cur = 1.0f;
        if (L > 0) {
            float acc = 1.0f;
            for (int j = L - 1; j >= 0; --j) {
                w[j] = acc;
                acc *= decay_log[j];
            }
            A_cur = acc;
        }

        // Single pass over S_base (read-only on fast path; fused fold+read on flush path!)
        if (do_flush) {
            const __m256 vA_L = _mm256_set1_ps(A_cur);
            __m256 vn_w[kDeltaLogMaxCap];
            float * st_flush = (hdr->base_ptr != nullptr) ? (hdr->base_ptr + state_head_offset) : (state_out + state_head_offset);
            if (hdr->base_ptr == state_in && n_tokens <= 6) {
                // Fused single-pass flush + base_sk/base_sq computation!
                for (int r0 = 0; r0 < head_dim; r0 += 8) {
                    for (int j = 0; j < L; ++j) {
                        vn_w[j] = _mm256_mul_ps(_mm256_set1_ps(w[j]), _mm256_loadu_ps(vn_log + (size_t)j * head_dim + r0));
                    }
                    __m256 bsk[6], bsq[6];
                    for (int t = 0; t < n_tokens; ++t) {
                        bsk[t] = _mm256_setzero_ps();
                        bsq[t] = _mm256_setzero_ps();
                    }
                    float * st = st_flush + r0;
                    for (int col = 0; col < head_dim; ++col) {
                        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(st + col * head_dim), vA_L);
                        for (int j = 0; j < L; ++j) {
                            s = _mm256_fmadd_ps(vn_w[j], _mm256_set1_ps(k_log[(size_t)j * head_dim + col]), s);
                        }
                        s = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s));
                        _mm256_storeu_ps(st + col * head_dim, s);
                        for (int t = 0; t < n_tokens; ++t) {
                            bsk[t] = _mm256_fmadd_ps(s, _mm256_set1_ps(k_ptrs[t][col]), bsk[t]);
                            bsq[t] = _mm256_fmadd_ps(s, _mm256_set1_ps(q_ptrs[t][col]), bsq[t]);
                        }
                    }
                    for (int t = 0; t < n_tokens; ++t) {
                        _mm256_store_ps(base_sk[t] + r0, bsk[t]);
                        _mm256_store_ps(base_sq[t] + r0, bsq[t]);
                    }
                }
            } else {
                iqk_deltalog_flush_head_avx2(st_flush, head_dim, L, decay_log, k_log, vn_log);
                for (int r0 = 0; r0 < head_dim; r0 += 8) {
                    const float * st = state_in + state_head_offset + r0;
                    for (int t0 = 0; t0 < n_tokens; t0 += 6) {
                        const int nt_sub = std::min(6, n_tokens - t0);
                        __m256 bsk[6], bsq[6];
                        for (int tt = 0; tt < nt_sub; ++tt) { bsk[tt] = _mm256_setzero_ps(); bsq[tt] = _mm256_setzero_ps(); }
                        for (int col = 0; col < head_dim; ++col) {
                            __m256 s = _mm256_loadu_ps(st + col * head_dim);
                            for (int tt = 0; tt < nt_sub; ++tt) {
                                bsk[tt] = _mm256_fmadd_ps(s, _mm256_set1_ps(k_ptrs[t0 + tt][col]), bsk[tt]);
                                bsq[tt] = _mm256_fmadd_ps(s, _mm256_set1_ps(q_ptrs[t0 + tt][col]), bsq[tt]);
                            }
                        }
                        for (int tt = 0; tt < nt_sub; ++tt) {
                            _mm256_store_ps(base_sk[t0 + tt] + r0, bsk[tt]);
                            _mm256_store_ps(base_sq[t0 + tt] + r0, bsq[tt]);
                        }
                    }
                }
            }
            A_cur = 1.0f;
        } else {
            // FAST PATH (7/8 rounds): READ-ONLY pass over S_base! ZERO writes to S_base or saved_steps!
            for (int r0 = 0; r0 < head_dim; r0 += 8) {
                const float * st = state_in + state_head_offset + r0;
                for (int t0 = 0; t0 < n_tokens; t0 += 6) {
                    const int nt_sub = std::min(6, n_tokens - t0);
                    __m256 bsk[6], bsq[6];
                    for (int tt = 0; tt < nt_sub; ++tt) { bsk[tt] = _mm256_setzero_ps(); bsq[tt] = _mm256_setzero_ps(); }
                    for (int col = 0; col < head_dim; ++col) {
                        __m256 s = _mm256_loadu_ps(st + col * head_dim);
                        for (int tt = 0; tt < nt_sub; ++tt) {
                            bsk[tt] = _mm256_fmadd_ps(s, _mm256_set1_ps(k_ptrs[t0 + tt][col]), bsk[tt]);
                            bsq[tt] = _mm256_fmadd_ps(s, _mm256_set1_ps(q_ptrs[t0 + tt][col]), bsq[tt]);
                        }
                    }
                    for (int tt = 0; tt < nt_sub; ++tt) {
                        _mm256_store_ps(base_sk[t0 + tt] + r0, bsk[tt]);
                        _mm256_store_ps(base_sq[t0 + tt] + r0, bsq[tt]);
                    }
                }
            }
        }

        // Pure L1-cache sequential recurrence over tokens t = 0..n_tokens-1
        for (int t = 0; t < n_tokens; ++t) {
            const int m = L_eff + t;
            const float * k_t = k_ptrs[t];
            const float * q_t = q_ptrs[t];
            const __m256 vA = _mm256_set1_ps(A_cur);
            for (int r = 0; r < head_dim; r += 8) {
                _mm256_store_ps(vp_buf + r, _mm256_mul_ps(_mm256_load_ps(base_sk[t] + r), vA));
                _mm256_store_ps(ov_buf + r, _mm256_mul_ps(_mm256_load_ps(base_sq[t] + r), vA));
            }
            for (int j = 0; j < m; ++j) {
                const float * kj = k_log + (size_t)j * head_dim;
                __m256 dk = _mm256_setzero_ps();
                __m256 dq = _mm256_setzero_ps();
                for (int c = 0; c < head_dim; c += 8) {
                    __m256 vkj = _mm256_loadu_ps(kj + c);
                    dk = _mm256_fmadd_ps(vkj, _mm256_loadu_ps(k_t + c), dk);
                    dq = _mm256_fmadd_ps(vkj, _mm256_loadu_ps(q_t + c), dq);
                }
                const __m256 vck = _mm256_set1_ps(w[j] * hsum_float_8(dk));
                const __m256 vcq = _mm256_set1_ps(w[j] * hsum_float_8(dq));
                const float * vnj = vn_log + (size_t)j * head_dim;
                for (int r = 0; r < head_dim; r += 8) {
                    __m256 vvn = _mm256_loadu_ps(vnj + r);
                    _mm256_store_ps(vp_buf + r, _mm256_fmadd_ps(vck, vvn, _mm256_load_ps(vp_buf + r)));
                    _mm256_store_ps(ov_buf + r, _mm256_fmadd_ps(vcq, vvn, _mm256_load_ps(ov_buf + r)));
                }
            }

            const float beta_val   = beta_p[t];
            const float decay      = decay_p[t];
            const float attn_score = attn_p[t];
            const float * v_t      = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;
            float * out_t          = out_data + out_head_offset + t * out_token_stride;
            float * vn_dst         = vn_log + (size_t)m * head_dim;
            float * k_dst          = k_log  + (size_t)m * head_dim;

            const __m256 c_beta  = _mm256_set1_ps(beta_val);
            const __m256 c_decay = _mm256_set1_ps(decay);
            const __m256 c_scale = _mm256_set1_ps(scale);
            const __m256 c_attn  = _mm256_set1_ps(attn_score);
            for (int r = 0; r < head_dim; r += 8) {
                __m256 vp = _mm256_load_ps(vp_buf + r);
                __m256 ov = _mm256_load_ps(ov_buf + r);
                __m256 vn = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + r), c_beta),
                                          _mm256_mul_ps(_mm256_mul_ps(vp, c_beta), c_decay));
                _mm256_storeu_ps(vn_dst + r, vn);
                _mm256_storeu_ps(out_t  + r, _mm256_fmadd_ps(vn, c_attn, _mm256_mul_ps(_mm256_mul_ps(ov, c_decay), c_scale)));
                _mm256_storeu_ps(k_dst  + r, _mm256_loadu_ps(k_t + r));
            }
            decay_log[m] = decay;
            for (int j = 0; j < m; ++j) {
                w[j] *= decay;
            }
            w[m] = 1.0f;
            A_cur *= decay;
        }
    }

    if (my_heads > 0) {
#if defined(__clang__) || defined(__GNUC__)
        const int finished = __atomic_fetch_add(&hdr->done_heads, my_heads, __ATOMIC_ACQ_REL) + my_heads;
#else
        const int finished = (int)_InterlockedExchangeAdd((volatile long *)&hdr->done_heads, my_heads) + my_heads;
#endif
        if (finished == total_heads) {
            hdr->base_ptr = state_out;
            hdr->prev_len = L_eff;
            hdr->len      = L_eff + n_tokens;
#if defined(__clang__) || defined(__GNUC__)
            __atomic_store_n(&hdr->done_heads, 0, __ATOMIC_RELEASE);
#else
            _InterlockedExchange((volatile long *)&hdr->done_heads, 0);
#endif
        }
    }
}
#endif

extern "C" IQK_API size_t iqk_deltalog_bytes(int n_heads, int head_dim, int cap) {
    const int cp = (cap + 15) & ~15;
    const size_t hb = (size_t)(cp + 2 * cap * head_dim) * sizeof(float);
    return (size_t)IQK_DELTALOG_HDR_BYTES + (size_t)n_heads * hb;
}

extern "C" IQK_API void iqk_deltalog_init(void * buf, int n_heads, int head_dim, int cap) {
    if (!buf) return;
    auto * hdr = (iqk_deltalog_hdr *) buf;
    std::memset(hdr, 0, IQK_DELTALOG_HDR_BYTES);
    hdr->magic    = IQK_DELTALOG_MAGIC;
    hdr->cap      = cap;
    hdr->len      = 0;
    hdr->prev_len = 0;
    hdr->n_heads  = n_heads;
    hdr->head_dim = head_dim;
    hdr->done_heads = 0;
    hdr->base_ptr = nullptr;
}

extern "C" IQK_API void iqk_deltalog_reset_layer(void * buf) {
    if (!buf) return;
    auto * hdr = (iqk_deltalog_hdr *) buf;
    if (hdr->magic == IQK_DELTALOG_MAGIC) {
        hdr->len      = 0;
        hdr->prev_len = 0;
        hdr->done_heads = 0;
    }
}

extern "C" IQK_API void iqk_deltalog_flush_layer(void * buf) {
    if (!buf) return;
    auto * hdr = (iqk_deltalog_hdr *) buf;
    if (hdr->magic != IQK_DELTALOG_MAGIC || hdr->len <= 0 || hdr->base_ptr == nullptr) {
        return;
    }
    const int n_heads  = hdr->n_heads;
    const int head_dim = hdr->head_dim;
    const int cap      = hdr->cap;
    const int L        = hdr->len;
    const int cp       = (cap + 15) & ~15;
    const size_t hb    = (size_t)(cp + 2 * cap * head_dim) * sizeof(float);
    for (int h = 0; h < n_heads; ++h) {
        float * base = (float *)((char *)buf + IQK_DELTALOG_HDR_BYTES + (size_t)h * hb);
        const float * decay_log = base;
        const float * k_log     = base + cp;
        const float * vn_log    = base + cp + (size_t)cap * head_dim;
        float * st_head         = hdr->base_ptr + (size_t)h * head_dim * head_dim;
#if defined __AVX2__ && !defined __AVX512F__
        iqk_deltalog_flush_head_avx2(st_head, head_dim, L, decay_log, k_log, vn_log);
#else
        float w[256];
        float acc = 1.0f;
        for (int j = L - 1; j >= 0; --j) { w[j] = acc; acc *= decay_log[j]; }
        for (int col = 0; col < head_dim; ++col) {
            float * st = st_head + (size_t)col * head_dim;
            for (int r = 0; r < head_dim; ++r) {
                float s = st[r] * acc;
                for (int j = 0; j < L; ++j) {
                    s += (w[j] * k_log[(size_t)j * head_dim + col]) * vn_log[(size_t)j * head_dim + r];
                }
                if (s < -1e6f) s = -1e6f;
                if (s >  1e6f) s =  1e6f;
                st[r] = s;
            }
        }
#endif
    }
    hdr->len      = 0;
    hdr->prev_len = 0;
    hdr->done_heads = 0;
}

#if defined __AVX2__ && !defined __AVX512F__
// Chunkwise WY Parallel Gated DeltaNet (arXiv:2412.06464) for PP (n_tokens >= 32, !saved_steps).
// Converts 32 sequential S-matrix passes into 1 fused read pass (S @ [K^T, Q^T]) + 1 rank-C update pass!
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_wy_avx2(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int ith, int nth) {
    constexpr int C = 32;
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = std::min(total_heads, h_start + heads_per_thread);

    static int g_dn_dyn = -1;
    if (g_dn_dyn < 0) {
        const char * e = std::getenv("GGML_DN_DYN_HEAD");
        g_dn_dyn = (e != nullptr) ? std::atoi(e) : 1;
    }
    static int g_dn_wy_split = -1;
    if (g_dn_wy_split < 0) {
        const char * e = std::getenv("GGML_DN_WY_SPLIT");
        g_dn_wy_split = (e != nullptr) ? std::atoi(e) : 1; // 1 = auto when total_heads % nth != 0
    }
    const bool use_dyn = (g_dn_dyn != 0 && g_iqk_tl_dyn_ctr != nullptr && nth > 1);
    const float scale = 1.0f / sqrtf((float) head_dim);
    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);

    // 2-Half L1D-Resident Row-Split (R_HALF = 64): doubles task count (32 -> 64) to eliminate
    // 5-vs-4 head straggler barriers on 7 threads AND shrinks S_loc from 64 KiB -> 32 KiB (L1D-resident!).
    if constexpr (head_dim == 128) {
        const bool do_split = (g_dn_wy_split >= 2) || (g_dn_wy_split == 1 && use_dyn && (total_heads % nth) != 0);
        if (do_split) {
            constexpr int R_HALF = 64;
            struct WyScratchHalf {
                alignas(32) float S_half[head_dim * R_HALF]; // 32 KiB -> fits in Skylake/Zen2 L1D!
                alignas(32) float M0[C][R_HALF];
                alignas(32) float M1[C][R_HALF];
                alignas(32) float VN[C][R_HALF];
                alignas(32) float K_dec_T[head_dim][C];
                float L_mat[C][C];
                float P_mat[C][C];
            };
            thread_local WyScratchHalf sch;
            float * S_half = sch.S_half;
            auto & M0 = sch.M0;
            auto & M1 = sch.M1;
            auto & VN = sch.VN;
            auto & K_dec_T = sch.K_dec_T;
            auto & L_mat = sch.L_mat;
            auto & P_mat = sch.P_mat;
            float g_cum[C], d_cum[C], beta_c[C];

            static const bool pair_cols = [] {
                const char * env = std::getenv("GGML_PP_WY_PAIR");
                return env != nullptr && std::atoi(env) != 0;
            }();

            const int total_tasks = total_heads * 2;
            const int tasks_per_t = (total_tasks + nth - 1) / nth;
            int t_static = ith * tasks_per_t;
            const int t_end = std::min(total_tasks, t_static + tasks_per_t);

            for (;;) {
                int task_id;
                if (use_dyn) {
                    task_id = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
                    if (task_id >= total_tasks) break;
                } else {
                    if (t_static >= t_end) break;
                    task_id = t_static++;
                }
                const int h_idx  = task_id >> 1;
                const int r_base = (task_id & 1) * R_HALF;
                const int batch_idx   = h_idx / n_heads;
                const int head_idx    = h_idx % n_heads;
                const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

                const int qkv_head_offset_kq = batch_idx * (head_dim * n_tokens * n_heads / gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
                const int g_batch_offset     = batch_idx * n_tokens * n_heads;
                const int state_head_offset  = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
                const int out_head_offset    = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
                const int out_token_stride   = head_dim * n_heads;

                for (int col = 0; col < head_dim; ++col) {
                    std::memcpy(S_half + col * R_HALF, state_in + state_head_offset + col * head_dim + r_base, R_HALF * sizeof(float));
                }

                for (int t0 = 0; t0 < n_tokens; t0 += C) {
                    const int nc = std::min(C, n_tokens - t0);
                    const float * k_base = k_data + qkv_head_offset_kq + t0 * head_dim;
                    const float * q_base = q_data + qkv_head_offset_kq + t0 * head_dim;

                    bool wy_safe = (nc >= 8);
                    float g_acc = 0.0f;
                    for (int t = 0; t < nc; ++t) {
                        const float g_val = g_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                        if (g_val > 0.5f || g_val < -1e4f || !(g_val == g_val)) { wy_safe = false; break; }
                        g_acc += g_val;
                        g_cum[t]  = g_acc;
                        d_cum[t]  = expf(g_acc);
                        const float beta_raw = beta_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                        beta_c[t] = 1.0f / (1.0f + expf(-beta_raw));
                    }

                    if (!wy_safe) {
                        for (int t = 0; t < nc; ++t) {
                            const float * q_t = q_base + t * head_dim;
                            const float * k_t = k_base + t * head_dim;
                            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + (t0 + t) * vnb1 + r_base;
                            float * out_t     = out_data + out_head_offset + (t0 + t) * out_token_stride + r_base;
                            __m256 vqksum = _mm256_setzero_ps();
                            for (int i = 0; i < head_dim; i += 8) {
                                vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
                            }
                            const float g_val    = g_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                            const float beta_val = 1.0f / (1.0f + expf(-beta_data[g_batch_offset + (t0 + t) * n_heads + head_idx]));
                            const float decay    = expf(fminf(g_val, 50.0f));
                            const float attn_sc  = hsum_float_8(vqksum) * scale;
                            const __m256 vd = _mm256_set1_ps(decay);
                            const __m256 cb = _mm256_set1_ps(beta_val);
                            const __m256 cs = _mm256_set1_ps(scale);
                            const __m256 ca = _mm256_set1_ps(attn_sc);
                            for (int r0 = 0; r0 < R_HALF; r0 += 16) {
                                __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
                                __m256 ov0 = _mm256_setzero_ps(), ov1 = _mm256_setzero_ps();
                                for (int col = 0; col < head_dim; ++col) {
                                    const float * sr = S_half + col * R_HALF + r0;
                                    __m256 s0 = _mm256_load_ps(sr);
                                    __m256 s1 = _mm256_load_ps(sr + 8);
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 vq = _mm256_set1_ps(q_t[col]);
                                    vp0 = _mm256_fmadd_ps(s0, vk, vp0);
                                    vp1 = _mm256_fmadd_ps(s1, vk, vp1);
                                    ov0 = _mm256_fmadd_ps(s0, vq, ov0);
                                    ov1 = _mm256_fmadd_ps(s1, vq, ov1);
                                }
                                __m256 vn0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + r0),     cb), _mm256_mul_ps(_mm256_mul_ps(vp0, cb), vd));
                                __m256 vn1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + r0 + 8), cb), _mm256_mul_ps(_mm256_mul_ps(vp1, cb), vd));
                                _mm256_storeu_ps(out_t + r0,     _mm256_fmadd_ps(vn0, ca, _mm256_mul_ps(_mm256_mul_ps(ov0, vd), cs)));
                                _mm256_storeu_ps(out_t + r0 + 8, _mm256_fmadd_ps(vn1, ca, _mm256_mul_ps(_mm256_mul_ps(ov1, vd), cs)));
                                for (int col = 0; col < head_dim; ++col) {
                                    float * sr = S_half + col * R_HALF + r0;
                                    __m256 vk = _mm256_set1_ps(k_t[col]);
                                    __m256 s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(_mm256_load_ps(sr),     vd))));
                                    __m256 s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(_mm256_load_ps(sr + 8), vd))));
                                    _mm256_store_ps(sr,     s0);
                                    _mm256_store_ps(sr + 8, s1);
                                }
                            }
                        }
                        continue;
                    }

                    // STEP 1: Fused 1-pass GEMM M0 = S_half @ K^T, M1 = S_half @ Q^T
                    for (int r0 = 0; r0 < R_HALF; r0 += 8) {
                        int tb = 0;
                        for (; tb + 4 <= nc; tb += 4) {
                            const float * kt0 = k_base + (tb + 0) * head_dim;
                            const float * kt1 = k_base + (tb + 1) * head_dim;
                            const float * kt2 = k_base + (tb + 2) * head_dim;
                            const float * kt3 = k_base + (tb + 3) * head_dim;
                            const float * qt0 = q_base + (tb + 0) * head_dim;
                            const float * qt1 = q_base + (tb + 1) * head_dim;
                            const float * qt2 = q_base + (tb + 2) * head_dim;
                            const float * qt3 = q_base + (tb + 3) * head_dim;
                            __m256 mk0 = _mm256_setzero_ps(), mk1 = _mm256_setzero_ps();
                            __m256 mk2 = _mm256_setzero_ps(), mk3 = _mm256_setzero_ps();
                            __m256 mq0 = _mm256_setzero_ps(), mq1 = _mm256_setzero_ps();
                            __m256 mq2 = _mm256_setzero_ps(), mq3 = _mm256_setzero_ps();
                            for (int col = 0; col < head_dim; ++col) {
                                __m256 s = _mm256_load_ps(S_half + col * R_HALF + r0);
                                mk0 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt0[col]), mk0);
                                mk1 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt1[col]), mk1);
                                mk2 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt2[col]), mk2);
                                mk3 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt3[col]), mk3);
                                mq0 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt0[col]), mq0);
                                mq1 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt1[col]), mq1);
                                mq2 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt2[col]), mq2);
                                mq3 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt3[col]), mq3);
                            }
                            _mm256_store_ps(M0[tb + 0] + r0, mk0);
                            _mm256_store_ps(M0[tb + 1] + r0, mk1);
                            _mm256_store_ps(M0[tb + 2] + r0, mk2);
                            _mm256_store_ps(M0[tb + 3] + r0, mk3);
                            _mm256_store_ps(M1[tb + 0] + r0, mq0);
                            _mm256_store_ps(M1[tb + 1] + r0, mq1);
                            _mm256_store_ps(M1[tb + 2] + r0, mq2);
                            _mm256_store_ps(M1[tb + 3] + r0, mq3);
                        }
                        for (; tb < nc; ++tb) {
                            const float * kt = k_base + tb * head_dim;
                            const float * qt = q_base + tb * head_dim;
                            __m256 mk = _mm256_setzero_ps();
                            __m256 mq = _mm256_setzero_ps();
                            for (int col = 0; col < head_dim; ++col) {
                                __m256 s = _mm256_load_ps(S_half + col * R_HALF + r0);
                                mk = _mm256_fmadd_ps(s, _mm256_set1_ps(kt[col]), mk);
                                mq = _mm256_fmadd_ps(s, _mm256_set1_ps(qt[col]), mq);
                            }
                            _mm256_store_ps(M0[tb] + r0, mk);
                            _mm256_store_ps(M1[tb] + r0, mq);
                        }
                    }

                    // STEP 2: Intra-chunk Gram matrices L[t][j] and P[t][j]
                    for (int t = 0; t < nc; ++t) {
                        const float * kt = k_base + t * head_dim;
                        const float * qt = q_base + t * head_dim;
                        for (int j = 0; j < t; ++j) {
                            const float * kj = k_base + j * head_dim;
                            __m256 dk0 = _mm256_setzero_ps(), dk1 = _mm256_setzero_ps();
                            __m256 dq0 = _mm256_setzero_ps(), dq1 = _mm256_setzero_ps();
                            for (int i = 0; i < head_dim; i += 16) {
                                __m256 kj0 = _mm256_loadu_ps(kj + i);
                                __m256 kj1 = _mm256_loadu_ps(kj + i + 8);
                                dk0 = _mm256_fmadd_ps(kj0, _mm256_loadu_ps(kt + i),     dk0);
                                dk1 = _mm256_fmadd_ps(kj1, _mm256_loadu_ps(kt + i + 8), dk1);
                                dq0 = _mm256_fmadd_ps(kj0, _mm256_loadu_ps(qt + i),     dq0);
                                dq1 = _mm256_fmadd_ps(kj1, _mm256_loadu_ps(qt + i + 8), dq1);
                            }
                            const float e_tj = expf(g_cum[t] - g_cum[j]);
                            L_mat[t][j] = beta_c[t] * e_tj * hsum_float_8(_mm256_add_ps(dk0, dk1));
                            P_mat[t][j] = scale     * e_tj * hsum_float_8(_mm256_add_ps(dq0, dq1));
                        }
                        {
                            __m256 dq0 = _mm256_setzero_ps(), dq1 = _mm256_setzero_ps();
                            for (int i = 0; i < head_dim; i += 16) {
                                dq0 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + i),     _mm256_loadu_ps(qt + i),     dq0);
                                dq1 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + i + 8), _mm256_loadu_ps(qt + i + 8), dq1);
                            }
                            P_mat[t][t] = scale * hsum_float_8(_mm256_add_ps(dq0, dq1));
                        }
                    }

                    // STEP 3: Exact L1D forward substitution for VN[t] and out[t] (rows [r_base..r_base+64))
                    for (int t = 0; t < nc; ++t) {
                        const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + (t0 + t) * vnb1 + r_base;
                        float * out_t     = out_data + out_head_offset + (t0 + t) * out_token_stride + r_base;
                        const __m256 vb   = _mm256_set1_ps(beta_c[t]);
                        const __m256 vbd  = _mm256_set1_ps(beta_c[t] * d_cum[t]);
                        const __m256 vsd  = _mm256_set1_ps(scale * d_cum[t]);
                        for (int r = 0; r < R_HALF; r += 16) {
                            __m256 vn0 = _mm256_fnmadd_ps(_mm256_load_ps(M0[t] + r),     vbd, _mm256_mul_ps(_mm256_loadu_ps(v_t + r),     vb));
                            __m256 vn1 = _mm256_fnmadd_ps(_mm256_load_ps(M0[t] + r + 8), vbd, _mm256_mul_ps(_mm256_loadu_ps(v_t + r + 8), vb));
                            __m256 ov0 = _mm256_mul_ps(_mm256_load_ps(M1[t] + r),     vsd);
                            __m256 ov1 = _mm256_mul_ps(_mm256_load_ps(M1[t] + r + 8), vsd);
                            for (int j = 0; j < t; ++j) {
                                __m256 vj0 = _mm256_load_ps(VN[j] + r);
                                __m256 vj1 = _mm256_load_ps(VN[j] + r + 8);
                                __m256 vl  = _mm256_set1_ps(L_mat[t][j]);
                                __m256 vp  = _mm256_set1_ps(P_mat[t][j]);
                                vn0 = _mm256_fnmadd_ps(vj0, vl, vn0);
                                vn1 = _mm256_fnmadd_ps(vj1, vl, vn1);
                                ov0 = _mm256_fmadd_ps(vj0, vp, ov0);
                                ov1 = _mm256_fmadd_ps(vj1, vp, ov1);
                            }
                            _mm256_store_ps(VN[t] + r,     vn0);
                            _mm256_store_ps(VN[t] + r + 8, vn1);
                            __m256 vpt = _mm256_set1_ps(P_mat[t][t]);
                            _mm256_storeu_ps(out_t + r,     _mm256_fmadd_ps(vn0, vpt, ov0));
                            _mm256_storeu_ps(out_t + r + 8, _mm256_fmadd_ps(vn1, vpt, ov1));
                        }
                    }

                    // STEP 4: Rank-C update S_half = d_tot * S_half + VN^T @ K_dec
                    const float g_end = g_cum[nc - 1];
                    for (int j = 0; j < nc; ++j) {
                        const float e_end = expf(g_end - g_cum[j]);
                        const float * kj  = k_base + j * head_dim;
                        for (int col = 0; col < head_dim; ++col) {
                            K_dec_T[col][j] = e_end * kj[col];
                        }
                    }
                    const __m256 vd_tot = _mm256_set1_ps(d_cum[nc - 1]);
                    if (pair_cols) {
                        for (int col = 0; col < head_dim; col += 2) {
                            float * a = S_half + col * R_HALF;
                            float * b = a + R_HALF;
                            for (int r = 0; r < R_HALF; r += 32) {
                                __m256 x[4], y[4];
                                for (int u = 0; u < 4; ++u) {
                                    x[u] = _mm256_mul_ps(_mm256_load_ps(a + r + 8*u), vd_tot);
                                    y[u] = _mm256_mul_ps(_mm256_load_ps(b + r + 8*u), vd_tot);
                                }
                                for (int j = 0; j < nc; ++j) {
                                    const __m256 ka = _mm256_set1_ps(K_dec_T[col][j]);
                                    const __m256 kb = _mm256_set1_ps(K_dec_T[col + 1][j]);
                                    for (int u = 0; u < 4; ++u) {
                                        const __m256 v = _mm256_load_ps(VN[j] + r + 8*u);
                                        x[u] = _mm256_fmadd_ps(v, ka, x[u]);
                                        y[u] = _mm256_fmadd_ps(v, kb, y[u]);
                                    }
                                }
                                for (int u = 0; u < 4; ++u) {
                                    _mm256_store_ps(a + r + 8*u, _mm256_max_ps(vmin, _mm256_min_ps(vmax, x[u])));
                                    _mm256_store_ps(b + r + 8*u, _mm256_max_ps(vmin, _mm256_min_ps(vmax, y[u])));
                                }
                            }
                        }
                    } else {
                        for (int col = 0; col < head_dim; ++col) {
                            float * s_col = S_half + col * R_HALF;
                            const float * kd = K_dec_T[col];
                            for (int r = 0; r < R_HALF; r += 32) {
                                __m256 s0 = _mm256_mul_ps(_mm256_load_ps(s_col + r),      vd_tot);
                                __m256 s1 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 8),  vd_tot);
                                __m256 s2 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 16), vd_tot);
                                __m256 s3 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 24), vd_tot);
                                for (int j = 0; j < nc; ++j) {
                                    __m256 vk = _mm256_set1_ps(kd[j]);
                                    const float * vnj = VN[j] + r;
                                    s0 = _mm256_fmadd_ps(_mm256_load_ps(vnj),      vk, s0);
                                    s1 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 8),  vk, s1);
                                    s2 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 16), vk, s2);
                                    s3 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 24), vk, s3);
                                }
                                _mm256_store_ps(s_col + r,      _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0)));
                                _mm256_store_ps(s_col + r + 8,  _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1)));
                                _mm256_store_ps(s_col + r + 16, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s2)));
                                _mm256_store_ps(s_col + r + 24, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s3)));
                            }
                        }
                    }
                }

                for (int col = 0; col < head_dim; ++col) {
                    std::memcpy(state_out + state_head_offset + col * head_dim + r_base, S_half + col * R_HALF, R_HALF * sizeof(float));
                }
            }
            return;
        }
    }

    struct WyScratch {
        alignas(32) float S_loc[head_dim * head_dim];
        alignas(32) float M0[C][head_dim];
        alignas(32) float M1[C][head_dim];
        alignas(32) float VN[C][head_dim];
        alignas(32) float K_dec_T[head_dim][C];
        float L_mat[C][C];
        float P_mat[C][C];
    };
    thread_local WyScratch sc;
    float * S_loc = sc.S_loc;
    auto & M0 = sc.M0;
    auto & M1 = sc.M1;
    auto & VN = sc.VN;
    auto & K_dec_T = sc.K_dec_T;
    auto & L_mat = sc.L_mat;
    auto & P_mat = sc.P_mat;
    float g_cum[C], d_cum[C], beta_c[C];

    int h_static = h_start;
    for (;;) {
        int h_idx;
        if (use_dyn) {
            h_idx = g_iqk_tl_dyn_ctr->fetch_add(1, std::memory_order_relaxed);
            if (h_idx >= total_heads) break;
        } else {
            if (h_static >= h_end) break;
            h_idx = h_static++;
        }
        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const int qkv_head_offset_kq = batch_idx * (head_dim * n_tokens * n_heads / gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int g_batch_offset     = batch_idx * n_tokens * n_heads;
        const int state_head_offset  = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset    = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride   = head_dim * n_heads;

        // Keep head's 64 KiB state in aligned L2-resident local buffer during the entire PP pass
        std::memcpy(S_loc, state_in + state_head_offset, sizeof(sc.S_loc));

        for (int t0 = 0; t0 < n_tokens; t0 += C) {
            const int nc = std::min(C, n_tokens - t0);
            const float * k_base = k_data + qkv_head_offset_kq + t0 * head_dim;
            const float * q_base = q_data + qkv_head_offset_kq + t0 * head_dim;

            bool wy_safe = (nc >= 8);
            float g_acc = 0.0f;
            for (int t = 0; t < nc; ++t) {
                const float g_val = g_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                // Negative g_val safely underflows expf(g_cum[t]-g_cum[j]) -> 0 without overflow;
                // only reject positive > 0.5, extreme < -1e4 (risking -inf - -inf), or NaN.
                if (g_val > 0.5f || g_val < -1e4f || !(g_val == g_val)) { wy_safe = false; break; }
                g_acc += g_val;
                g_cum[t]  = g_acc;
                d_cum[t]  = expf(g_acc);
                const float beta_raw = beta_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                beta_c[t] = 1.0f / (1.0f + expf(-beta_raw));
            }

            if (!wy_safe) {
                // Exact sequential fallback for tiny tail or positive-decay edge case
                for (int t = 0; t < nc; ++t) {
                    const float * q_t = q_base + t * head_dim;
                    const float * k_t = k_base + t * head_dim;
                    const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + (t0 + t) * vnb1;
                    float * out_t     = out_data + out_head_offset + (t0 + t) * out_token_stride;
                    __m256 vqksum = _mm256_setzero_ps();
                    for (int i = 0; i < head_dim; i += 8) {
                        vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
                    }
                    const float g_val    = g_data[g_batch_offset + (t0 + t) * n_heads + head_idx];
                    const float beta_val = 1.0f / (1.0f + expf(-beta_data[g_batch_offset + (t0 + t) * n_heads + head_idx]));
                    const float decay    = expf(fminf(g_val, 50.0f));
                    const float attn_sc  = hsum_float_8(vqksum) * scale;
                    const __m256 vd = _mm256_set1_ps(decay);
                    const __m256 cb = _mm256_set1_ps(beta_val);
                    const __m256 cs = _mm256_set1_ps(scale);
                    const __m256 ca = _mm256_set1_ps(attn_sc);
                    for (int r0 = 0; r0 < head_dim; r0 += 16) {
                        __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
                        __m256 ov0 = _mm256_setzero_ps(), ov1 = _mm256_setzero_ps();
                        for (int col = 0; col < head_dim; ++col) {
                            const float * sr = S_loc + col * head_dim + r0;
                            __m256 s0 = _mm256_load_ps(sr);
                            __m256 s1 = _mm256_load_ps(sr + 8);
                            __m256 vk = _mm256_set1_ps(k_t[col]);
                            __m256 vq = _mm256_set1_ps(q_t[col]);
                            vp0 = _mm256_fmadd_ps(s0, vk, vp0);
                            vp1 = _mm256_fmadd_ps(s1, vk, vp1);
                            ov0 = _mm256_fmadd_ps(s0, vq, ov0);
                            ov1 = _mm256_fmadd_ps(s1, vq, ov1);
                        }
                        __m256 vn0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + r0),     cb), _mm256_mul_ps(_mm256_mul_ps(vp0, cb), vd));
                        __m256 vn1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + r0 + 8), cb), _mm256_mul_ps(_mm256_mul_ps(vp1, cb), vd));
                        _mm256_storeu_ps(out_t + r0,     _mm256_fmadd_ps(vn0, ca, _mm256_mul_ps(_mm256_mul_ps(ov0, vd), cs)));
                        _mm256_storeu_ps(out_t + r0 + 8, _mm256_fmadd_ps(vn1, ca, _mm256_mul_ps(_mm256_mul_ps(ov1, vd), cs)));
                        for (int col = 0; col < head_dim; ++col) {
                            float * sr = S_loc + col * head_dim + r0;
                            __m256 vk = _mm256_set1_ps(k_t[col]);
                            __m256 s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(_mm256_load_ps(sr),     vd))));
                            __m256 s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(_mm256_load_ps(sr + 8), vd))));
                            _mm256_store_ps(sr,     s0);
                            _mm256_store_ps(sr + 8, s1);
                        }
                    }
                }
                continue;
            }

            // STEP 1: Fused 1-pass GEMM M0 = S_loc @ K^T, M1 = S_loc @ Q^T
            // 8 rows x 4 tokens (8 YMM accumulators: 8 FMAs per 1 load of S_loc, zero spills!)
            for (int r0 = 0; r0 < head_dim; r0 += 8) {
                int tb = 0;
                for (; tb + 4 <= nc; tb += 4) {
                    const float * kt0 = k_base + (tb + 0) * head_dim;
                    const float * kt1 = k_base + (tb + 1) * head_dim;
                    const float * kt2 = k_base + (tb + 2) * head_dim;
                    const float * kt3 = k_base + (tb + 3) * head_dim;
                    const float * qt0 = q_base + (tb + 0) * head_dim;
                    const float * qt1 = q_base + (tb + 1) * head_dim;
                    const float * qt2 = q_base + (tb + 2) * head_dim;
                    const float * qt3 = q_base + (tb + 3) * head_dim;
                    __m256 mk0 = _mm256_setzero_ps(), mk1 = _mm256_setzero_ps();
                    __m256 mk2 = _mm256_setzero_ps(), mk3 = _mm256_setzero_ps();
                    __m256 mq0 = _mm256_setzero_ps(), mq1 = _mm256_setzero_ps();
                    __m256 mq2 = _mm256_setzero_ps(), mq3 = _mm256_setzero_ps();
                    for (int col = 0; col < head_dim; ++col) {
                        __m256 s = _mm256_load_ps(S_loc + col * head_dim + r0);
                        mk0 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt0[col]), mk0);
                        mk1 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt1[col]), mk1);
                        mk2 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt2[col]), mk2);
                        mk3 = _mm256_fmadd_ps(s, _mm256_set1_ps(kt3[col]), mk3);
                        mq0 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt0[col]), mq0);
                        mq1 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt1[col]), mq1);
                        mq2 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt2[col]), mq2);
                        mq3 = _mm256_fmadd_ps(s, _mm256_set1_ps(qt3[col]), mq3);
                    }
                    _mm256_store_ps(M0[tb + 0] + r0, mk0);
                    _mm256_store_ps(M0[tb + 1] + r0, mk1);
                    _mm256_store_ps(M0[tb + 2] + r0, mk2);
                    _mm256_store_ps(M0[tb + 3] + r0, mk3);
                    _mm256_store_ps(M1[tb + 0] + r0, mq0);
                    _mm256_store_ps(M1[tb + 1] + r0, mq1);
                    _mm256_store_ps(M1[tb + 2] + r0, mq2);
                    _mm256_store_ps(M1[tb + 3] + r0, mq3);
                }
                for (; tb < nc; ++tb) {
                    const float * kt = k_base + tb * head_dim;
                    const float * qt = q_base + tb * head_dim;
                    __m256 mk = _mm256_setzero_ps();
                    __m256 mq = _mm256_setzero_ps();
                    for (int col = 0; col < head_dim; ++col) {
                        __m256 s = _mm256_load_ps(S_loc + col * head_dim + r0);
                        mk = _mm256_fmadd_ps(s, _mm256_set1_ps(kt[col]), mk);
                        mq = _mm256_fmadd_ps(s, _mm256_set1_ps(qt[col]), mq);
                    }
                    _mm256_store_ps(M0[tb] + r0, mk);
                    _mm256_store_ps(M1[tb] + r0, mq);
                }
            }

            // STEP 2: Intra-chunk Gram matrices L[t][j] (j<t) and P[t][j] (j<=t) in L1D
            for (int t = 0; t < nc; ++t) {
                const float * kt = k_base + t * head_dim;
                const float * qt = q_base + t * head_dim;
                for (int j = 0; j < t; ++j) {
                    const float * kj = k_base + j * head_dim;
                    __m256 dk0 = _mm256_setzero_ps(), dk1 = _mm256_setzero_ps();
                    __m256 dq0 = _mm256_setzero_ps(), dq1 = _mm256_setzero_ps();
                    for (int i = 0; i < head_dim; i += 16) {
                        __m256 kj0 = _mm256_loadu_ps(kj + i);
                        __m256 kj1 = _mm256_loadu_ps(kj + i + 8);
                        dk0 = _mm256_fmadd_ps(kj0, _mm256_loadu_ps(kt + i),     dk0);
                        dk1 = _mm256_fmadd_ps(kj1, _mm256_loadu_ps(kt + i + 8), dk1);
                        dq0 = _mm256_fmadd_ps(kj0, _mm256_loadu_ps(qt + i),     dq0);
                        dq1 = _mm256_fmadd_ps(kj1, _mm256_loadu_ps(qt + i + 8), dq1);
                    }
                    const float e_tj = expf(g_cum[t] - g_cum[j]);
                    L_mat[t][j] = beta_c[t] * e_tj * hsum_float_8(_mm256_add_ps(dk0, dk1));
                    P_mat[t][j] = scale     * e_tj * hsum_float_8(_mm256_add_ps(dq0, dq1));
                }
                {
                    __m256 dq0 = _mm256_setzero_ps(), dq1 = _mm256_setzero_ps();
                    for (int i = 0; i < head_dim; i += 16) {
                        dq0 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + i),     _mm256_loadu_ps(qt + i),     dq0);
                        dq1 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + i + 8), _mm256_loadu_ps(qt + i + 8), dq1);
                    }
                    P_mat[t][t] = scale * hsum_float_8(_mm256_add_ps(dq0, dq1));
                }
            }

            // STEP 3: Exact L1D forward substitution for VN[t] and out[t]
            for (int t = 0; t < nc; ++t) {
                const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + (t0 + t) * vnb1;
                float * out_t     = out_data + out_head_offset + (t0 + t) * out_token_stride;
                const __m256 vb   = _mm256_set1_ps(beta_c[t]);
                const __m256 vbd  = _mm256_set1_ps(beta_c[t] * d_cum[t]);
                const __m256 vsd  = _mm256_set1_ps(scale * d_cum[t]);
                for (int r = 0; r < head_dim; r += 16) {
                    __m256 vn0 = _mm256_fnmadd_ps(_mm256_load_ps(M0[t] + r),     vbd, _mm256_mul_ps(_mm256_loadu_ps(v_t + r),     vb));
                    __m256 vn1 = _mm256_fnmadd_ps(_mm256_load_ps(M0[t] + r + 8), vbd, _mm256_mul_ps(_mm256_loadu_ps(v_t + r + 8), vb));
                    __m256 ov0 = _mm256_mul_ps(_mm256_load_ps(M1[t] + r),     vsd);
                    __m256 ov1 = _mm256_mul_ps(_mm256_load_ps(M1[t] + r + 8), vsd);
                    for (int j = 0; j < t; ++j) {
                        __m256 vj0 = _mm256_load_ps(VN[j] + r);
                        __m256 vj1 = _mm256_load_ps(VN[j] + r + 8);
                        __m256 vl  = _mm256_set1_ps(L_mat[t][j]);
                        __m256 vp  = _mm256_set1_ps(P_mat[t][j]);
                        vn0 = _mm256_fnmadd_ps(vj0, vl, vn0);
                        vn1 = _mm256_fnmadd_ps(vj1, vl, vn1);
                        ov0 = _mm256_fmadd_ps(vj0, vp, ov0);
                        ov1 = _mm256_fmadd_ps(vj1, vp, ov1);
                    }
                    _mm256_store_ps(VN[t] + r,     vn0);
                    _mm256_store_ps(VN[t] + r + 8, vn1);
                    __m256 vpt = _mm256_set1_ps(P_mat[t][t]);
                    _mm256_storeu_ps(out_t + r,     _mm256_fmadd_ps(vn0, vpt, ov0));
                    _mm256_storeu_ps(out_t + r + 8, _mm256_fmadd_ps(vn1, vpt, ov1));
                }
            }

            // STEP 4: Rank-C update S_loc = d_tot * S_loc + VN^T @ K_dec
            // Pack K_dec_T[col][j] = exp(g_cum[nc-1] - g_cum[j]) * k[j][col]
            const float g_end = g_cum[nc - 1];
            for (int j = 0; j < nc; ++j) {
                const float e_end = expf(g_end - g_cum[j]);
                const float * kj  = k_base + j * head_dim;
                for (int col = 0; col < head_dim; ++col) {
                    K_dec_T[col][j] = e_end * kj[col];
                }
            }
            const __m256 vd_tot = _mm256_set1_ps(d_cum[nc - 1]);
            // Pair columns to reuse each VN load twice. Eight independent
            // accumulators hide FMA latency. Keep j order and clipping intact.
            static const bool pair_cols = [] {
                const char * env = std::getenv("GGML_PP_WY_PAIR");
                return env != nullptr && std::atoi(env) != 0;
            }();
            if (pair_cols) {
                static_assert(head_dim % 32 == 0, "WY row tile");
                for (int col = 0; col < head_dim; col += 2) {
                    float * a = S_loc + col * head_dim;
                    float * b = a + head_dim;
                    for (int r = 0; r < head_dim; r += 32) {
                        __m256 x[4], y[4];
                        for (int u = 0; u < 4; ++u) {
                            x[u] = _mm256_mul_ps(_mm256_load_ps(a+r+8*u), vd_tot);
                            y[u] = _mm256_mul_ps(_mm256_load_ps(b+r+8*u), vd_tot);
                        }
                        for (int j = 0; j < nc; ++j) {
                            const __m256 ka = _mm256_set1_ps(K_dec_T[col][j]);
                            const __m256 kb = _mm256_set1_ps(K_dec_T[col+1][j]);
                            for (int u = 0; u < 4; ++u) {
                                const __m256 v = _mm256_load_ps(VN[j]+r+8*u);
                                x[u] = _mm256_fmadd_ps(v, ka, x[u]);
                                y[u] = _mm256_fmadd_ps(v, kb, y[u]);
                            }
                        }
                        for (int u = 0; u < 4; ++u) {
                            _mm256_store_ps(a+r+8*u, _mm256_max_ps(vmin, _mm256_min_ps(vmax, x[u])));
                            _mm256_store_ps(b+r+8*u, _mm256_max_ps(vmin, _mm256_min_ps(vmax, y[u])));
                        }
                    }
                }
                continue;
            }
            for (int col = 0; col < head_dim; ++col) {
                float * s_col = S_loc + col * head_dim;
                const float * kd = K_dec_T[col];
                for (int r = 0; r < head_dim; r += 32) {
                    __m256 s0 = _mm256_mul_ps(_mm256_load_ps(s_col + r),      vd_tot);
                    __m256 s1 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 8),  vd_tot);
                    __m256 s2 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 16), vd_tot);
                    __m256 s3 = _mm256_mul_ps(_mm256_load_ps(s_col + r + 24), vd_tot);
                    for (int j = 0; j < nc; ++j) {
                        __m256 vk = _mm256_set1_ps(kd[j]);
                        const float * vnj = VN[j] + r;
                        s0 = _mm256_fmadd_ps(_mm256_load_ps(vnj),      vk, s0);
                        s1 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 8),  vk, s1);
                        s2 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 16), vk, s2);
                        s3 = _mm256_fmadd_ps(_mm256_load_ps(vnj + 24), vk, s3);
                    }
                    _mm256_store_ps(s_col + r,      _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0)));
                    _mm256_store_ps(s_col + r + 8,  _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1)));
                    _mm256_store_ps(s_col + r + 16, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s2)));
                    _mm256_store_ps(s_col + r + 24, _mm256_max_ps(vmin, _mm256_min_ps(vmax, s3)));
                }
            }
        }

        std::memcpy(state_out + state_head_offset, S_loc, sizeof(sc.S_loc));
    }
}
#endif

template <int head_dim>
void iqk_fused_delta_net_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
#ifdef __ARM_NEON
    iqk_fused_delta_net_neon_impl<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
            q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
    return;
#endif
#if defined __AVX2__ && !defined __AVX512F__
    if (saved_steps != nullptr && state_step_stride == 0 && n_seqs == 1 && n_tokens >= 1 && n_tokens <= kDeltaLogMaxTokens && state_out == state_in) {
        const auto * hdr = (const iqk_deltalog_hdr *) saved_steps;
        if (hdr->magic == IQK_DELTALOG_MAGIC && hdr->head_dim == head_dim && hdr->n_heads == n_heads &&
            hdr->cap <= kDeltaLogMaxCap && n_tokens <= hdr->cap) {
            iqk_fused_delta_net_deltalog_avx2<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, (void *) saved_steps, ith, nth);
            return;
        }
    }
    if (saved_steps == nullptr && n_tokens >= 32 && head_dim == 128) {
        static int g_dn_wy = -1;
        if (g_dn_wy < 0) {
            const char * e = std::getenv("GGML_DN_WY");
            g_dn_wy = (e != nullptr) ? std::atoi(e) : 1;
        }
        if (g_dn_wy != 0) {
            iqk_fused_delta_net_wy_avx2<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
            return;
        }
    }
    {
        static int g_dn_opt = -1;
        if (g_dn_opt < 0) {
            const char * e = std::getenv("GGML_DN_OPT");
            g_dn_opt = (e != nullptr) ? std::atoi(e) : 1;
        }
        if (g_dn_opt != 0 && ((n_heads * n_seqs) % nth == 0 || n_tokens < 32 || saved_steps != nullptr)) {
            iqk_fused_delta_net_avx2_fused<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
            return;
        }
    }
    if (n_tokens >= 32 && !saved_steps) {
        iqk_fused_delta_net_rows<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
        return;
    }
#endif
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;

#ifdef __AVX2__
    static_assert(head_dim % 8 == 0);
#endif

    const float scale = 1.0f / sqrtf((float) head_dim);

#ifdef __AVX512F__
    __m512 v_prime[head_dim/16], out_val[head_dim/16];
#else
    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];
#endif

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride = head_dim;
        const int g_batch_offset   = batch_idx * n_tokens * n_heads;
        const int state_head_offset = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset  = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride = head_dim * n_heads;

        float * state = state_out + state_head_offset;
        if (state_out != state_in) {
            for (int i = 0; i < head_dim * head_dim; ++i) {
                state[i] = state_in[state_head_offset + i];
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            float kq_sum    = 0.0f;
#if defined __AVX512F__
            auto vqksum = _mm512_setzero_ps();
            for (int i = 0; i < head_dim; i += 16) {
                auto vq = _mm512_loadu_ps(q_t + i);
                auto vk = _mm512_loadu_ps(k_t + i);
                vqksum = _mm512_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = _mm512_reduce_add_ps(vqksum);
#elif defined __AVX2__
            auto vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                auto vq = _mm256_loadu_ps(q_t + i);
                auto vk = _mm256_loadu_ps(k_t + i);
                vqksum = _mm256_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = hsum_float_8(vqksum);
#else
            for (int i = 0; i < head_dim; ++i) {
                kq_sum += k_t[i] * q_t[i];
            }
#endif

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

#ifdef __AVX512F__
            for (int j = 0; j < head_dim/16; ++j) {
                v_prime[j] = out_val[j] = _mm512_setzero_ps();
            }
            for (int col = 0; col < head_dim; ++col) {
                auto k_col = _mm512_set1_ps(k_t[col]);
                auto q_col = _mm512_set1_ps(q_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto s = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    v_prime[j] = _mm512_fmadd_ps(s, k_col, v_prime[j]);
                    out_val[j] = _mm512_fmadd_ps(s, q_col, out_val[j]);
                }
            }
            auto c1 = _mm512_set1_ps(beta_val);
            auto c2 = _mm512_set1_ps(beta_val*decay);
            auto c3 = _mm512_set1_ps(decay*scale);
            auto c4 = _mm512_set1_ps(attn_score);
            for (int j = 0; j < head_dim/16; ++j) {
                auto v = _mm512_loadu_ps(v_t + 16*j);
                v_prime[j] = _mm512_sub_ps(_mm512_mul_ps(v, c1), _mm512_mul_ps(v_prime[j], c2));
                auto oval = _mm512_fmadd_ps(v_prime[j], c4, _mm512_mul_ps(out_val[j], c3));
                _mm512_storeu_ps(out_t + 16*j, oval);
            }
            auto vmin = _mm512_set1_ps(-1e6f);
            auto vmax = _mm512_set1_ps( 1e6f);
            auto vd   = _mm512_set1_ps(decay);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm512_set1_ps(k_t[col]);
                for (int j = 0; j < head_dim/16; ++j) {
                    auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                    vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                    _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                }
            }
#else
            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

#ifdef __AVX2__
            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            float * this_state = (saved_steps && t + 1 < n_tokens)
                ? (saved_steps + state_head_offset + t * state_step_stride)
                : nullptr;
            if (this_state) {
                for (int col = 0; col < head_dim; ++col) {
                    auto vk = _mm256_set1_ps(k_t[col]);
                    float * s_row = state + col * head_dim;
                    float * sv_row = this_state + col * head_dim;
                    for (int row = 0; row < head_dim; row += 8) {
                        auto vs = _mm256_loadu_ps(s_row + row);
                        auto vn = _mm256_loadu_ps(v_new_buf + row);
                        vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                        vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                        _mm256_storeu_ps(s_row + row, vs);
                        _mm256_storeu_ps(sv_row + row, vs);
                    }
                }
            } else {
                for (int col = 0; col < head_dim; ++col) {
                    auto vk = _mm256_set1_ps(k_t[col]);
                    float * s_row = state + col * head_dim;
                    for (int row = 0; row < head_dim; row += 8) {
                        auto vs = _mm256_loadu_ps(s_row + row);
                        auto vn = _mm256_loadu_ps(v_new_buf + row);
                        vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                        vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                        _mm256_storeu_ps(s_row + row, vs);
                    }
                }
            }
#else
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    float s = state[row + col * head_dim];
                    s = decay * s + v_new_buf[row] * k_col;
                    state[row + col * head_dim] = fminf(fmaxf(s, -1e6f), 1e6f);
                }
            }
            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
#endif
#endif

#ifdef __AVX512F__
            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
#endif
        }
    }
}
}

bool iqk_fused_delta_net(int head_dim, int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    if (head_dim != 64 && head_dim != 128) {
        return false;
    }
    if (head_dim == 64) {
        iqk_fused_delta_net_impl<64>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, saved_steps, state_step_stride, ith, nth);
    } else {
        iqk_fused_delta_net_impl<128>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, saved_steps, state_step_stride, ith, nth);
    }
    return true;
}

namespace {
constexpr int k_indexer_chunks = 64;
constexpr int k_n_bucket = 64;
// an I32 mask holds the visible count of each row
int iqk_indexer_n_kv(const struct ggml_tensor * dst) {
    auto m = dst->src[3];
    auto c = dst->src[4];
    return m->type != GGML_TYPE_I32 ? m->ne[0] : c ? c->ne[0] : dst->src[0]->ne[1];
}
static inline ggml_type iqk_idx_choose_k_type(const struct ggml_tensor * k, const struct ggml_tensor * q, int nth, int & num_k_rows) {
    auto k_type = k->type;
    num_k_rows = 1;
    if (q->ne[2] >= nth) {
        const int eff_ny = (k_type == GGML_TYPE_Q8_0 && q->ne[2] >= 4 * nth)
            ? std::min<int>(64, (int)(q->ne[1] * (q->ne[2] / nth)))
            : (int)q->ne[1];
        auto requant_type = MulMat::is_dequant_better(k_type, eff_ny);
        if (requant_type != k_type) {
            int nr = MulMat::num_rows(requant_type);
            if (k->ne[1] % nr == 0 && k_indexer_chunks % nr == 0) {
                k_type = requant_type;
                num_k_rows = nr;
            }
        }
    }
    return k_type;
}

size_t iqk_idx_topk_work_wbs_per_thread(const struct ggml_tensor * dst, int nth) {
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto c = dst->src[4];
    auto n_kv = iqk_indexer_n_kv(dst);
    if (q->ne[2] >= nth) {
        int num_k_rows = 1;
        auto k_type = iqk_idx_choose_k_type(k, q, nth, num_k_rows);
        size_t size = 0;
        auto tt = ggml_internal_get_type_traits(k_type);
        if (tt.is_quantized && tt.vec_dot_type != q->type) {
            auto row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
            size = row_size_q * q->ne[1];
        }
#ifdef __aarch64__
        else if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32) {
            size = ggml_row_size(GGML_TYPE_F16, q->ne[0]) * q->ne[1];   // q is converted to f16 (no f16 x f32 kernel on arm)
        }
#endif
        size += k_indexer_chunks * q->ne[1] * sizeof(float);
        size += n_kv * sizeof(float);
        size += n_kv * sizeof(int32_t);
        if (c) size += k->ne[1] * sizeof(float);
        if (dst->op_params[2] != 0) {
            const int n_b = n_kv/(int) dst->op_params[1];
            size += n_b * sizeof(float);
            size += ((n_b + 31)/32) * sizeof(uint32_t);
        }
#ifdef __AVX2__
        if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32 && k->ne[1] % 32 == 0 && q->ne[1] % 8 == 0) {
            size += 32*k->ne[0]*sizeof(float); // K repacked into row-interleaved floats
            size += 32*q->ne[1]*sizeof(float);
        }
#endif
        // We will not use iqk_bucket_sort for batch processing, so
        // no need to allocate the extra work buffers.
        //size += (2*k->ne[1] + k_n_bucket)*sizeof(int);
        size = GGML_PAD(size, 128);
        return size;
    }
    return 0;
}
// TODO: SIMDify
inline void iqk_f16_to_f32(int n, const ggml_fp16_t * x, float * y) {
    for (int i = 0; i < n; ++i) {
        y[i] = GGML_FP16_TO_FP32(x[i]);
    }
}
void iqk_indexer_group_max(int n_b, int group_size, const float * score, float * group_score) {
    for (int b = 0; b < n_b; ++b) {
        const float * s = score + b*group_size;
        float mx = -INFINITY;
        for (int i = 0; i < group_size; ++i) {
            mx = fmaxf(mx, s[i]);
        }
        group_score[b] = mx;
    }
    for (int b = n_b - 1; b >= 0; --b) {
        if (group_score[b] > -INFINITY) {
            group_score[b] = FLT_MAX;
            break;
        }
    }
}

void iqk_indexer_group_keep(int n_kv, int n_b, int group_size, int n_top_groups,
        const int32_t * group_ids, float * score, uint32_t * kept) {
    const int nword = (n_b + 31)/32;
    for (int i = 0; i < nword; ++i) {
        kept[i] = 0;
    }
    for (int j = 0; j < n_top_groups; ++j) {
        const int b = group_ids[j];
        if (b >= 0 && b < n_b) {
            kept[b >> 5] |= 1u << (b & 31);
        }
    }
    for (int col = 0; col < n_kv; ++col) {
        const int b = col/group_size;
        if ((kept[b >> 5] & (1u << (b & 31))) == 0) {
            score[col] = -INFINITY;
        }
    }
}

void iqk_indexer_mask_row(const struct ggml_tensor * m, int iq, int first, int n, float * y) {
    auto row = (const char *)m->data + iq*m->nb[1];
    if (m->type == GGML_TYPE_F32) {
        std::memcpy(y, (const float *)row + first, n*sizeof(float));
    } else if (m->type == GGML_TYPE_F16) {
        iqk_f16_to_f32(n, (const ggml_fp16_t *)row + first, y);
    } else {
        auto n_visible = *(const int32_t *)row;
        for (int j = 0; j < n; ++j) y[j] = first + j < n_visible ? 0.0f : -INFINITY;
    }
}

#ifdef __AVX2__
inline float hmin_f32_8(__m256 x) {
    __m128 min4 = _mm_min_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    min4 = _mm_min_ps(min4, _mm_movehl_ps(min4, min4));
    min4 = _mm_min_ss(min4, _mm_movehdup_ps(min4));
    return  _mm_cvtss_f32(min4);
}
#endif

// Note: result is not actually sorted in decreasing order, we just get the indices of the ntop
//       values stored in idx.
// In micro-benchmark testing this code outperforms std::partial_sort by a factor of 4-6
// (factors, not percentages!).
// For DS4 running CPU-only this translates into a 3% better TG at a context of 128k tokens.
void iqk_bucket_topk(int nval, int ntop, float * values, int * idx, int * idx_inf, int nbucket, int * counts,
        int * idx_aux) {
#if 0
    int ngood = nval;
    while (ngood > 0 && values[ngood-1] == -INFINITY) --ngood;
    if (ngood <= ntop) {
        for (int j = 0; j < ntop; ++j) idx[j] = j;
        return;
    }
    float max = values[0], min = values[0];
#ifdef __AVX2__
    auto vmax = _mm256_loadu_ps(values);
    auto vmin = vmax;
    auto vidx = _mm256_set_epi32(7,6,5,4,3,2,1,0);
    auto vstep = _mm256_set1_epi32(8);
    _mm256_storeu_si256((__m256i *)idx, vidx);
    for (int j = 1; j < ngood/8; ++j) {
        auto v = _mm256_loadu_ps(values + 8*j);
        vidx = _mm256_add_epi32(vidx, vstep);
        _mm256_storeu_si256((__m256i *)idx + j, vidx);
        vmax = _mm256_max_ps(vmax, v);
        vmin = _mm256_min_ps(vmin, v);
    }
    max = hmax_f32_8(vmax);
    min = hmin_f32_8(vmin);
    for (int j = 8*(ngood/8); j < ngood; ++j) {
        float v = values[j];
        max = std::max(max, v);
        min = std::min(min, v);
        idx[j] = j;
    }
#else
    for (int j = 0; j < ngood; ++j) {
        float v = values[j];
        max = std::max(max, v);
        min = std::min(min, v);
        idx[j] = j;
    }
#endif
#else
    // If we knew that we don't have -inf values, we could do this more efficiently.
    // But we don't. At least not for sure.
    // Oh, I did measure using the above commented out code, which assumes that
    // -inf values if present are at the end, and I saw no real performance difference.
    int ngood = 0, ninf = 0;
    float max = values[0], min = values[0];
    for (int j = 0; j < nval; ++j) {
        if (float v = values[j]; v > -INFINITY) {
            values[ngood] = v;
            idx[ngood++] = j;
            max = std::max(max, v);
            min = std::min(min, v);
        } else {
            idx_inf[ninf++] = j;
        }
    }
#endif
    if (ngood <= ntop) {
        for (int j = ngood; j < ntop; ++j) idx[j] = idx_inf[j-ngood];
        return;
    }
    if (max - min < 1e-6f) return; // we got basically the same values, so it doesn't matter which we pick
    // bv is rounded, so for v close to max av*v + bv can be negative once |bv| >= 2^24 (values clustered
    // tightly around a large magnitude). This is why the bucket index is clamped from below as well.
    float av = (nbucket - 0.75f)/(min - max);
    float bv = -av*max;
#ifdef __AVX2__
    auto v_av = _mm256_set1_ps(av);
    auto v_bv = _mm256_set1_ps(bv);
    for (int i = 0; i < nbucket; ++i) counts[i] = 0;
    for (int j = 0; j < ngood/8; ++j) {
        auto v = _mm256_loadu_ps(values + 8*j);
        auto xv = _mm256_fmadd_ps(v_av, v, v_bv);
        auto iv = _mm256_cvtps_epi32(xv);
        iv = _mm256_min_epi32(iv, _mm256_set1_epi32(nbucket-1));
        iv = _mm256_max_epi32(iv, _mm256_setzero_si256());
        auto aux = idx_aux + 8*j;
        _mm256_storeu_si256((__m256i *)aux, iv);
        for (int k = 0; k < 8; ++k) ++counts[aux[k]];
    }
    for (int j = 8*(ngood/8); j < ngood; ++j) {
        int i = int(av*values[j] + bv);
        i = std::max(0, std::min(i, nbucket-1));
        idx_aux[j] = i;
        ++counts[i];
    }
#else
    for (int i = 0; i < nbucket; ++i) counts[i] = 0;
    for (int j = 0; j < ngood; ++j) {
        int i = int(av*values[j] + bv);
        i = std::max(0, std::min(i, nbucket-1));
        idx_aux[j] = i;
        ++counts[i];
    }
#endif
    int last_bucket = 0;
    int sum = 0;
    for (; last_bucket < nbucket-1; ++last_bucket) {
        sum += counts[last_bucket];
        if (sum >= ntop) break;
    }
    if (idx[ngood-1] != ngood-1) {
        // Some -inf values were not at the end, so values[] (compacted above) no longer lines up with the
        // indices the comparator below uses. Put the values back where they came from.
        for (int j = ngood-1; j >= 0; --j) values[idx[j]] = values[j];
        for (int j = 0; j < ninf; ++j) values[idx_inf[j]] = -INFINITY;
    }
    int nhave = 0, nlast = 0;
    for (int j = 0; j < ngood; ++j) {
        if (idx_aux[j] < last_bucket) {
            idx[nhave++] = idx[j];
        } else if (idx_aux[j] == last_bucket) {
            idx_inf[nlast++] = idx[j];
        }
    }
    int n_extra = ntop - nhave;
    auto compare = [values] (int l, int r) {
        return values[l] > values[r];
    };
    if (2*n_extra < nlast) {
        std::partial_sort(idx_inf, idx_inf + n_extra, idx_inf + nlast, compare);
    } else {
        std::sort(idx_inf, idx_inf + nlast, compare);
    }
    for (int j = 0; j < n_extra; ++j) idx[nhave + j] = idx_inf[j];
}
#ifdef __AVX2__
inline void iqk_repack_f16(int nrows, int n_per_row, const char * k_in, size_t nb, float * k_out) {
    __m256 xv[4];
    for (int row = 0; row < nrows; row += 4) {
        for (int i = 0; i < n_per_row/8; ++i) {
            for (int k = 0; k < 4; ++k) {
                xv[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k_in + (row + k)*nb) + i));
            }
            auto t0 = _mm256_unpacklo_ps(xv[0], xv[1]);
            auto t1 = _mm256_unpacklo_ps(xv[2], xv[3]);
            auto t2 = _mm256_unpackhi_ps(xv[0], xv[1]);
            auto t3 = _mm256_unpackhi_ps(xv[2], xv[3]);
            xv[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
            xv[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
            xv[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
            xv[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
            _mm256_storeu_ps(k_out, xv[0]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[1]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[2]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[3]); k_out += 8;
        }
    }
}
template <int nrc_y> inline void iqk_mul_f32_f32_r(int n_per_row, int n_rows, size_t nby, const float * x, const float * y_in,
        float * result) {
    __m256 vx[4];
    const float * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = y_in + nby*iy;
    for (int row = 0; row < n_rows; row += 4) {
        __m256 acc[nrc_y] = {};
        for (int ib = 0; ib < n_per_row/8; ++ib) {
            for (int k = 0; k < 4; ++k) vx[k] = _mm256_loadu_ps(x + 8*k);
            x += 32;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto vy = _mm256_loadu_ps(y[iy] + 8*ib);
                acc[iy] = _mm256_fmadd_ps(vx[0], _mm256_shuffle_ps(vy, vy, 0x00), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[1], _mm256_shuffle_ps(vy, vy, 0x55), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[2], _mm256_shuffle_ps(vy, vy, 0xaa), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[3], _mm256_shuffle_ps(vy, vy, 0xff), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            _mm_storeu_ps(result + n_rows*iy + row, sum);
        }
    }
}
#endif
}

size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor * dst, int nthread) {
    auto k = dst->src[0];
    auto q = dst->src[1];
    if (q->ne[2] >= nthread) {
        size_t common_size = 0;
        int num_k_rows = 1;
        auto requant_type = iqk_idx_choose_k_type(k, q, nthread, num_k_rows);
        if (requant_type != k->type) {
            common_size = ggml_row_size(requant_type, k->ne[0]) * k->ne[1];
        }
        return common_size + iqk_idx_topk_work_wbs_per_thread(dst, nthread) * nthread;
    }
    size_t size = 0;
    auto tt = ggml_internal_get_type_traits(k->type);
    if (tt.is_quantized && tt.vec_dot_type != q->type) {
        auto row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
        size = row_size_q * q->ne[1] * q->ne[2];
    }
#ifdef __aarch64__
    else if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32) {
        size = ggml_row_size(GGML_TYPE_F16, q->ne[0]) * q->ne[1] * q->ne[2];
    }
#endif
    auto n_kv = iqk_indexer_n_kv(dst);
    size_t serial_size = size;
    serial_size += n_kv * q->ne[1] * sizeof(float);
    serial_size += n_kv * sizeof(float);
    serial_size += n_kv * sizeof(int32_t);
    serial_size += (size_t(2)*n_kv + k_n_bucket)*sizeof(int);
    if (dst->op_params[2] != 0) {
        const int n_b = n_kv/(int) dst->op_params[1];
        serial_size += n_b * sizeof(float);
        serial_size += ((n_b + 31)/32) * sizeof(uint32_t);
    }
    // Batched multi-token TG (2 <= q->ne[2] < nthread): single pass over K for all q->ne[2] tokens
    size_t batch_size = size;
    batch_size += (size_t)k->ne[1] * (size_t)q->ne[1] * (size_t)q->ne[2] * sizeof(float);
    batch_size += (size_t)k->ne[1] * (size_t)q->ne[2] * sizeof(float);
    return std::max(serial_size, batch_size);
}

bool iqk_indexer_topk(struct ggml_tensor * dst, void * work_buffer, barrier_t barrier, void * barrier_data, int ith, int nth) {
    if (dst->op != GGML_OP_INDEXER_TOPK) {
        return false;
    }
    auto op = ggml_unary_op(dst->op_params[0]);
    if (op != GGML_UNARY_OP_RELU) {
        return false;
    }
    int n_top_k = dst->ne[0];
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];
    const int  group_size    = (int) dst->op_params[1];
    const bool select_groups = dst->op_params[2] != 0;
    auto c = select_groups ? nullptr : dst->src[4];
    auto bm = dst->src[6];
    auto top_k_out = select_groups ? dst->src[5] : nullptr;
    if (k->ne[2] != 1 || k->ne[3] != 1) return false;
    int n_kv = iqk_indexer_n_kv(dst);
    int n_b  = 0;
    if (select_groups) {
        if (group_size <= 1 || n_kv % group_size != 0 || k->ne[1] != n_kv) return false;
        n_b = n_kv/group_size;
        if (n_top_k <= 0 || n_top_k > n_b) return false;
        if (top_k_out && (top_k_out->type != GGML_TYPE_I32 || top_k_out->ne[0] <= 0 ||
                    top_k_out->ne[0] > n_kv || top_k_out->ne[1] != q->ne[2])) return false;
    } else {
        if (top_k_out) return false;
        if (c) {
            GGML_ASSERT(c->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_nrows(c) == 1);
            GGML_ASSERT(c->ne[0] == n_kv);
        } else {
            if (k->ne[1] != n_kv) return false;
        }
        if (n_kv <= n_top_k) return false;
    }
    if (k->ne[0] != q->ne[0]) return false;
    if (q->ne[2] != m->ne[1]) return false;
    if (q->ne[1] != w->ne[0]) return false;
    if (q->ne[2] != w->ne[1]) return false;
    if (q->type != GGML_TYPE_F32) return false;
    if (m->type != GGML_TYPE_F32 && m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32) return false;

    auto work_size = iqk_idx_topk_work_wbs_per_thread(dst, nth);
    auto work_all = (char *)work_buffer;
    ggml_from_float_t from_float = nullptr;

    int num_k_rows = 1;
    auto k_type = iqk_idx_choose_k_type(k, q, nth, num_k_rows);

    auto tt = ggml_internal_get_type_traits(k_type);

    size_t quantize_size = 0;
    auto q_type = q->type;
    auto row_size_q = q->nb[1];
    if (tt.is_quantized && tt.vec_dot_type != q->type) {
        auto ttq = ggml_internal_get_type_traits(tt.vec_dot_type);
        from_float = ttq.from_float;
        row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
        quantize_size = row_size_q * q->ne[1];
        q_type = tt.vec_dot_type;
    }
#ifdef __aarch64__
    else if (k_type == GGML_TYPE_F16 && q_type == GGML_TYPE_F32) {
        // arm: iqk_set_kernels_float provides f16 x f16 but not f16 x f32; convert the q rows to f16
        auto ttq = ggml_internal_get_type_traits(GGML_TYPE_F16);
        from_float = ttq.from_float;
        row_size_q = ggml_row_size(GGML_TYPE_F16, q->ne[0]);
        quantize_size = row_size_q * q->ne[1];
        q_type = GGML_TYPE_F16;
    }
#endif

    MulMat mm;
    if (!MulMat::prepare(int(k_type), int(q_type), k->ne[0], mm, q->ne[1])) {
        return false;
    }

    auto k_data = k->data;
    auto k_nb1  = k->nb[1];
    if (k_type != k->type) {
        auto row_size = ggml_row_size(k_type, k->ne[0]);
        k_data = work_all;
        work_all += row_size * k->ne[1];
        int nk_tot = k->ne[1] / num_k_rows;
        int npt = (nk_tot + nth - 1)/nth;
        int first = npt*ith;
        int last  = std::min(nk_tot, first + npt);
        if (last > first) {
            if (!iqk_convert_repack(int(k->type), k->ne[0], (const char *)k->data + first*num_k_rows*k->nb[1], k->nb[1],
                        (char *)k_data + first*num_k_rows*row_size, k->ne[0], (last - first)*num_k_rows)) {
                GGML_ABORT("Fatal error");
            }
        }
        k_nb1 = row_size;
        barrier(barrier_data);
    }

    // Batched PP fast path: when K was repacked (e.g. Q8_0 -> Q8_0_R8), process G=4 query tokens
    // simultaneously (G*q->ne[1]=16 columns -> L1D-cached AVX2 16-col kernel + 4x fewer K-cache reads + bmask skip).
    if (q->ne[2] >= nth && k_type != k->type && from_float && !select_groups && c && (q->ne[1] * 4 <= 32)) {
        constexpr int kG = 4;
        const int n_h = (int)q->ne[1];
        const int n_k = (int)k->ne[1];
        thread_local std::vector<char>    tl_q;
        thread_local std::vector<float>   tl_kq;
        thread_local std::vector<float>   tl_score;
        thread_local std::vector<int32_t> tl_aux;
        thread_local std::vector<int32_t> tl_sorted;
        const size_t need_q = (size_t)kG * (size_t)n_h * row_size_q;
        if (tl_q.size()      < need_q)                         tl_q.resize(need_q);
        if (tl_kq.size()     < (size_t)k_indexer_chunks * kG * n_h) tl_kq.resize((size_t)k_indexer_chunks * kG * n_h);
        if (tl_score.size()  < (size_t)kG * (size_t)n_k)       tl_score.resize((size_t)kG * (size_t)n_k);
        if (tl_aux.size()    < (size_t)n_kv)                   tl_aux.resize((size_t)n_kv);
        if (tl_sorted.size() < (size_t)n_kv)                   tl_sorted.resize((size_t)n_kv);

        MulMat mm_b;
        if (MulMat::prepare(int(k_type), int(q_type), k->ne[0], mm_b, kG * n_h)) {
            const int n_step = (n_k + k_indexer_chunks - 1) / k_indexer_chunks;
            for (int iq0 = kG * ith; iq0 < q->ne[2]; iq0 += kG * nth) {
                const int G = std::min<int>(kG, (int)q->ne[2] - iq0);
                const uint32_t * bmask_g[kG];
                const float    * w_g[kG];
                bool all_bmask = (bm != nullptr);
                for (int t = 0; t < G; ++t) {
                    const int iq = iq0 + t;
                    bmask_g[t] = bm ? (const uint32_t *)((const char *)bm->data + iq * bm->nb[1]) : nullptr;
                    w_g[t]     = (const float *)((const char *)w->data + w->nb[1] * iq);
                    const char * this_q = (const char *)q->data + iq * q->nb[2];
                    char * dst_q = tl_q.data() + (size_t)t * n_h * row_size_q;
                    for (int ih = 0; ih < n_h; ++ih) {
                        from_float((const float *)(this_q + ih * q->nb[1]), dst_q + ih * row_size_q, q->ne[0]);
                    }
                }
                for (int i_step = 0; i_step < n_step; ++i_step) {
                    const int ik = i_step * k_indexer_chunks;
                    const int nk = std::min(k_indexer_chunks, n_k - ik);
                    if (all_bmask && nk == 64) {
                        uint32_t any_vis = 0;
                        const int bw = ik >> 5;
                        for (int t = 0; t < G; ++t) any_vis |= (bmask_g[t][bw] | bmask_g[t][bw + 1]);
                        if (any_vis == 0) {
                            for (int t = 0; t < G; ++t) {
                                std::memset(tl_score.data() + (size_t)t * n_k + ik, 0, (size_t)nk * sizeof(float));
                            }
                            continue;
                        }
                    }
                    DataInfo info{tl_kq.data(), tl_q.data(), (size_t)nk, (size_t)row_size_q, 0, 1, nullptr, 0};
                    mm_b.mul_mat_NxM(k->ne[0], (const char *)k_data + (size_t)ik * k_nb1, k_nb1, info, nk, G * n_h);
                    for (int t = 0; t < G; ++t) {
                        float * sc_t = tl_score.data() + (size_t)t * n_k + ik;
                        const float * kq_t = tl_kq.data() + (size_t)t * n_h * nk;
                        const float * wt = w_g[t];
#ifdef __AVX2__
                        if constexpr (k_indexer_chunks == 64) {
                            if (nk == 64) {
                                __m256 acc[8];
                                for (int j = 0; j < 8; ++j) acc[j] = _mm256_setzero_ps();
                                const __m256 vzero = _mm256_setzero_ps();
                                for (int i = 0; i < n_h; ++i) {
                                    const __m256 wi = _mm256_set1_ps(wt[i]);
                                    for (int j = 0; j < 8; ++j) {
                                        acc[j] = _mm256_fmadd_ps(wi, _mm256_max_ps(vzero, _mm256_loadu_ps(kq_t + 8 * j)), acc[j]);
                                    }
                                    kq_t += 64;
                                }
                                for (int j = 0; j < 8; ++j) _mm256_storeu_ps(sc_t + 8 * j, acc[j]);
                                continue;
                            }
                        }
#endif
                        for (int j = 0; j < nk; ++j) sc_t[j] = 0.0f;
                        for (int i = 0; i < n_h; ++i) {
                            const float wi = wt[i];
                            for (int j = 0; j < nk; ++j) {
                                const float relu = kq_t[j] > 0.0f ? kq_t[j] : 0.0f;
                                sc_t[j] += wi * relu;
                            }
                            kq_t += nk;
                        }
                    }
                }
                // Run exact top-K per token t in [0, G)
                for (int t = 0; t < G; ++t) {
                    const int iq = iq0 + t;
                    float * score = tl_score.data() + (size_t)t * n_k;
                    const uint32_t * bmask = bmask_g[t];
                    int32_t * sorted = tl_sorted.data();
                    if (bmask && n_k > n_top_k / group_size) {
                        for (int j = 0; j < n_k; ++j) {
                            if ((bmask[j >> 5] & (1u << (j & 31))) == 0) score[j] = -INFINITY;
                            sorted[j] = j;
                        }
                        const int nneed = n_top_k / group_size;
                        std::nth_element(sorted, sorted + nneed, sorted + n_k,
                            [score](int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                        auto result = (int *)((char *)dst->data + dst->nb[1] * iq);
                        for (int j = 0; j < nneed; ++j) {
                            for (int kk = 0; kk < group_size; ++kk) result[group_size * j + kk] = sorted[j] * group_size + kk;
                        }
                        const uint32_t * extra = bmask + (n_k + 31) / 32;
                        for (int kk = 0; kk < group_size - 1; ++kk) result[group_size * nneed + kk] = (int)extra[kk];
                        continue;
                    }
                    for (int j = 0; j < n_kv; ++j) sorted[j] = j;
                    if (m->type == GGML_TYPE_F16 && group_size > 1) {
                        const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                        auto row = (const uint16_t *)((const char *)m->data + iq * m->nb[1]);
                        auto frow = (const ggml_half *)row;
                        int last_visible = -1;
                        int first_visible = 0;
                        for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                        if (first_visible < n_kv) {
                            for (int j = first_visible + group_size - 1; j < n_kv; j += group_size) {
                                if (row[j] == 0) last_visible = j;
                            }
                            const int nhave = (last_visible + 1 - first_visible) / group_size;
                            const int nneed = n_top_k / group_size;
                            if (nhave <= nneed) {
                                for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(first_visible + j, n_kv - 1);
                            } else {
                                int32_t * aux = tl_aux.data();
                                first_visible /= group_size;
                                for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                                std::nth_element(aux, aux + nneed, aux + nhave,
                                    [score](int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                                for (int j = 0; j < nneed; ++j) {
                                    for (int kk = 0; kk < group_size; ++kk) sorted[group_size * j + kk] = group_size * aux[j] + kk;
                                }
                                int nextra = 0;
                                auto extra_sorted = sorted + group_size * nneed;
                                for (int j = (first_visible + nhave) * group_size; j < n_kv && nextra < group_size - 1; ++j) {
                                    if (frow[j] == h_boost) extra_sorted[nextra++] = j;
                                }
                                int last_kv = n_kv - 1;
                                for (; nextra < group_size - 1; ++nextra) extra_sorted[nextra] = last_kv--;
                            }
                        }
                    } else {
                        float * score_c = (float *)tl_aux.data();
                        iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                        auto idx = (const int32_t *)c->data;
                        for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                        std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv,
                            [score_c](int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
                    }
                    std::memcpy((char *)dst->data + dst->nb[1] * iq, sorted, n_top_k * sizeof(int32_t));
                }
            }
            return true;
        }
    }

    auto work = work_all + ith*work_size;

    if (q->ne[2] >= nth) {
        auto kq = (float *)(work + quantize_size);
        auto score = kq + k_indexer_chunks*q->ne[1];
        auto score_c = c ? score + k->ne[1] : score;
        auto sorted = (int32_t *)(score_c + n_kv);
        auto slice_end = (char *)work + work_size;
        auto kept = (uint32_t *)(slice_end - ((n_b + 31)/32)*sizeof(uint32_t));
        auto group_score = (float *)((char *)kept - n_b*sizeof(float));
        //auto idx_inf = sorted + k->ne[1];
        //auto idx_aux = idx_inf + k->ne[1];
        //auto counts  = idx_aux + k->ne[1];
        for (int iq = ith; iq < q->ne[2]; iq += nth) {
            auto bmask = (c && bm) ? (const uint32_t *)((const char *)bm->data + iq*bm->nb[1]) : nullptr;
            auto this_q = (const char *)q->data + iq*q->nb[2];
            auto this_w = (const float *)((const char *)w->data + w->nb[1]*iq);
            bool done = false;
            int first_k = 0, last_k = k->ne[1];
            if (false && c && m->type == GGML_TYPE_F16 && group_size > 1) {
                // Something is wrong with this code (and that's why the 'false && ...').
                // Do you see the bug?
                // If you do, fix it! It saves a bunch of computations when we have multiple sequences.
                const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                auto frow = (const ggml_half *)row;
                int last_visible = -1;
                int first_visible = 0;
                for (; first_visible < n_kv && row[first_visible] != 0; first_visible += group_size);
                if (first_visible < n_kv) {
                    for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                        if (row[j] == 0) last_visible = j;
                    }
                    int nhave = (last_visible + 1 - first_visible) / group_size;
                    int nneed = n_top_k / group_size;
                    if (nhave <= nneed) {
                        auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                        for (int j = 0; j < group_size*nhave; ++j) result[j] = first_visible + j;
                        int nin = group_size*nhave;
                        for (int j = first_visible + group_size*nhave + 1; j < n_kv && nin < n_top_k; ++j) {
                            if (frow[j] == h_boost) result[nin++] = j;
                        }
                        for (; nin < n_top_k; ++nin) result[nin] = n_kv - 1;
                        continue;
                    }
                    first_k = first_visible / group_size;
                    last_k  = (last_visible + 1) / group_size;
                    if ((last_k - first_k) % 32 != 0) {
                        int n32 = 32*((last_k - first_k)/32) + 32;
                        last_k  = std::min<int>(first_k + n32, k->ne[1]);
                        first_k = last_k - n32;
                        GGML_ASSERT(first_k >= 0);
                    }
                    for (int j = 0; j < first_k; ++j) score[j] = -INFINITY;
                    for (int j = last_k; j < int(k->ne[1]); ++j) score[j] = -INFINITY;
                } else {
                    auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                    for (int j = 0; j < n_top_k; ++j) result[j] = j;
                    continue;
                }
            }
#ifdef __AVX2__
            if (k_type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32 && k->ne[1] % 32 == 0 && q->ne[1] % 8 == 0) {
                auto k_repacked = (float *)(sorted + n_kv);
                auto kq_local = k_repacked + 32*k->ne[0];
                for (int ik = first_k; ik < last_k; ik += 32) {
                    if (bmask && bmask[ik/32] == 0) {
                        continue;
                    }
                    iqk_repack_f16(32, k->ne[0], (const char *)k->data + k->nb[1]*ik, k->nb[1], k_repacked);
                    for (int iq = 0; iq < (int)q->ne[1]; iq += 8) {
                        iqk_mul_f32_f32_r<8>(k->ne[0], 32, q->nb[1]/sizeof(float), k_repacked,
                                (const float *)(this_q + iq*q->nb[1]), kq_local + 32*iq);
                    }
                    __m256 acc[4];
                    if (c) {
                        for (int i = 0; i < 4; ++i) acc[i] = _mm256_setzero_ps();
                    } else if (m->type == GGML_TYPE_I32) {
                        iqk_indexer_mask_row(m, iq, ik, 32, score + ik);
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_loadu_ps(score + ik + 8*k);
                    } else if (m->type == GGML_TYPE_F32) {
                        auto m32 = (const float *)((const char *)m->data + iq*m->nb[1]) + ik;
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_loadu_ps(m32 + 8*k);
                    } else {
                        auto m16 = (const ggml_fp16_t *)((const char *)m->data + iq*m->nb[1]) + ik;
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)m16 + k));
                    }
                    auto kq_i = kq_local;
                    for (int i = 0; i < int(q->ne[1]); ++i) {
                        auto vw = _mm256_set1_ps(this_w[i]);
                        for (int k = 0; k < 4; ++k) {
                            auto relu = _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(kq_i + 8*k));
                            acc[k] = _mm256_fmadd_ps(vw, relu, acc[k]);
                        }
                        kq_i += 32;
                    }
                    for (int k = 0; k < 4; ++k) _mm256_storeu_ps(score + ik + 8*k, acc[k]);
                }
                done = true;
            }
#endif
            if (!done) {
            if (from_float) {
                for (int ih = 0; ih < q->ne[1]; ++ih) from_float((const float *)(this_q + ih*q->nb[1]), work + ih*row_size_q, q->ne[0]);
                this_q = work;
            }
            int n_visible_k = last_k - first_k;
            int n_step = (n_visible_k + k_indexer_chunks - 1)/k_indexer_chunks;
            for (int i_step = 0; i_step < n_step; ++i_step) {
                int nk = std::min(k_indexer_chunks, last_k - (first_k + i_step*k_indexer_chunks));
                DataInfo info{kq, this_q, (size_t)nk, (size_t)row_size_q, 0, 1, nullptr, 0};
                mm.mul_mat_NxM(k->ne[0], (const char *)k_data + first_k + i_step*k_indexer_chunks*k_nb1, k_nb1, info, nk, q->ne[1]);

                auto kq_i = kq;
                auto this_score = score + first_k + i_step*k_indexer_chunks;

                if (!c) {
                    iqk_indexer_mask_row(m, iq, first_k + i_step*k_indexer_chunks, nk, this_score);
                } else {
                    for (int i = 0; i < nk; ++i) this_score[i] = 0;
                }
#ifdef __AVX2__
                if constexpr (k_indexer_chunks == 64) {
                    if (nk == k_indexer_chunks) {
                        __m256 acc[k_indexer_chunks/8];
                        for (int j = 0; j < k_indexer_chunks/8; ++j) acc[j] = _mm256_loadu_ps(this_score + 8*j);
                        for (int i = 0; i < int(q->ne[1]); ++i) {
                            auto wi = _mm256_set1_ps(this_w[i]);
                            for (int j = 0; j < k_indexer_chunks/8; ++j) {
                                auto relu = _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(kq_i + 8*j));
                                acc[j] = _mm256_fmadd_ps(wi, relu, acc[j]);
                            }
                            kq_i += k_indexer_chunks;
                        }
                        for (int j = 0; j < k_indexer_chunks/8; ++j) _mm256_storeu_ps(this_score + 8*j, acc[j]);
                        continue;
                    }
                }
#endif
                for (int i = 0; i < int(q->ne[1]); ++i) {
                    float wi = this_w[i];
                    for (int j = 0; j < nk; ++j) {
                        float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                        this_score[j] += wi * relu;
                    }
                    kq_i += nk;
                }
            }
            }

            // Here iqk_bucket_topk is not faster than just using std::partial_sort, so no need to allocate the extra
            // work buffers.
            // iqk_bucket_topk(k->ne[1], n_top_k, score, sorted, idx_inf, k_n_bucket, counts, idx_aux);

            if (select_groups) {
                iqk_indexer_group_max(n_b, group_size, score, group_score);
                for (int j = 0; j < n_b; ++j) sorted[j] = j;
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_b,
                        [group_score] (int32_t l, int32_t r) -> bool { return group_score[l] > group_score[r]; });
                std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
                if (top_k_out) {
                    const int n_top_out = (int) top_k_out->ne[0];
                    iqk_indexer_group_keep(n_kv, n_b, group_size, n_top_k, sorted, score, kept);
                    for (int j = 0; j < n_kv; ++j) sorted[j] = j;
                    std::partial_sort(sorted, sorted + n_top_out, sorted + n_kv,
                            [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r]; });
                    std::memcpy((char *)top_k_out->data + top_k_out->nb[1]*iq, sorted, n_top_out*sizeof(int32_t));
                }
                continue;
            }
            if (bmask && k->ne[1] > n_top_k / group_size) {
                for (int j = 0; j < int(k->ne[1]); ++j) {
                    if ((bmask[j >> 5] & (1u << (j & 31))) == 0) score[j] = -INFINITY;
                    sorted[j] = j;
                }
                int nneed = n_top_k / group_size;
                std::nth_element(sorted, sorted + nneed, sorted + k->ne[1], [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                for (int j = 0; j < nneed; ++j) {
                    for (int k = 0; k < group_size; ++k) result[group_size*j + k] = sorted[j]*group_size + k;
                }
                auto extra = bmask + (k->ne[1] + 31)/32;
                for (int k = 0; k < group_size-1; ++k) result[group_size*nneed + k] = extra[k];
                continue;
            }
            for (int j = 0; j < n_kv; ++j) sorted[j] = j;
            if (c) {
                if (m->type == GGML_TYPE_F16 && group_size > 1) {
                    const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                    auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                    auto frow = (const ggml_half *)row;
                    int last_visible = -1;
                    int first_visible = 0;
                    for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                    if (first_visible < n_kv) {
                        for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                            if (row[j] == 0) last_visible = j;
                        }
                        int nhave = (last_visible + 1 - first_visible) / group_size;
                        int nneed = n_top_k / group_size;
                        if (nhave <= nneed) {
                            for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(first_visible + j, n_kv - 1);
                        } else {
                            GGML_ASSERT(nneed <= k->ne[1]);
                            auto aux = (int *)score_c;
                            first_visible /= group_size;
                            for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                            //std::nth_element is slightly faster than std::partial_sort. Leaving it here commented out so we remember we tried.
                            //std::partial_sort(aux, aux + nneed, aux + std::min<int>(k->ne[1], nhave+1), [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            std::nth_element(aux, aux + nneed, aux + nhave, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            for (int j = 0; j < nneed; ++j) {
                                for (int k = 0; k < group_size; ++k) sorted[group_size*j + k] = group_size*aux[j] + k;
                            }
                            int nextra = 0;
                            auto extra_sorted = sorted + group_size*nneed;
                            for (int j = (first_visible + nhave)*group_size; j < n_kv && nextra < group_size - 1; ++j) {
                                if (frow[j] == h_boost) extra_sorted[nextra++] = j;
                            }
                            int last_kv = n_kv - 1;
                            for (; nextra < group_size - 1; ++nextra) extra_sorted[nextra] = last_kv--;
                        }
                    }
                } else {
                    iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                    auto idx = (const int32_t *)c->data;
                    for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                    std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score_c] (int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
                }
            } else {
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r]; });
            }
            std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
        }
        return true;
    }

    if (k->ne[1] % 32 != 0) return false; // we can assume cache size is a multiple of at least 32
    int n32 = k->ne[1] / 32;

    // We have more than 1 thread per q row
    // To not make it too complicated, let's just have all threads process the same row

    int npt = (n32 + nth - 1)/nth;
    int ith_mid = nth;
    int n_this_thread = npt;
    int first = ith*npt;
    if (npt*nth > n32) {
        ith_mid = n32 - nth*(npt - 1);
        if (ith >= ith_mid) {
            --n_this_thread;
            first = ith_mid*npt + (ith - ith_mid)*n_this_thread;
        }
    }
    n_this_thread *= 32;
    first *= 32;
    auto q_data = (const char *)q->data;
    auto qnb2 = q->nb[2];
    if (from_float) {
        auto quantized = (char *)work_buffer;
        if (ith < q->ne[2]) {
            auto this_q = q_data + ith*q->nb[2];
            for (int ih = 0; ih < q->ne[1]; ++ih) from_float((const float *)(this_q + ih*q->nb[1]), quantized + quantize_size*ith + ih*row_size_q, q->ne[0]);
        }
        qnb2 = quantize_size;
        q_data = quantized;
        work += quantize_size;

        barrier(barrier_data);
    }
    // Batched multi-token TG fast path (2 <= q->ne[2] < nth, !select_groups):
    // Reads K-cache ONCE for all q->ne[2] tokens (instead of 2..5x), uses 1 barrier instead of 2*q->ne[2],
    // and runs per-token nth_element top-K in parallel across threads.
    if (q->ne[2] >= 2 && !select_groups && from_float && c) {
        const int n_q = (int)q->ne[2];
        const int n_h = (int)q->ne[1];
        const int n_k = (int)k->ne[1];
        auto kq_all    = (float *)((char *)work_buffer + quantize_size * n_q);
        auto score_all = kq_all + (size_t)n_k * n_h * n_q;
        if (n_this_thread > 0) {
            float * kq_th = kq_all + (size_t)first * n_h * n_q;
            DataInfo info{kq_th, q_data, (size_t)n_this_thread, (size_t)row_size_q, 0, 1, nullptr, 0};
            mm.mul_mat_NxM(k->ne[0], (const char *)k->data + (size_t)first * k->nb[1], k->nb[1], info, n_this_thread, n_h * n_q);
            for (int iq = 0; iq < n_q; ++iq) {
                float * sc_th = score_all + (size_t)iq * n_k + first;
                const float * this_w = (const float *)((const char *)w->data + w->nb[1] * iq);
                const float * kq_i   = kq_th + (size_t)iq * n_h * n_this_thread;
                for (int j = 0; j < n_this_thread; ++j) sc_th[j] = 0.0f;
                for (int i = 0; i < n_h; ++i) {
                    const float wi = this_w[i];
#ifdef __AVX2__
                    const __m256 vwi = _mm256_set1_ps(wi);
                    const __m256 vz  = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= n_this_thread; j += 8) {
                        __m256 s = _mm256_loadu_ps(sc_th + j);
                        __m256 r = _mm256_max_ps(vz, _mm256_loadu_ps(kq_i + j));
                        _mm256_storeu_ps(sc_th + j, _mm256_fmadd_ps(vwi, r, s));
                    }
                    for (; j < n_this_thread; ++j) {
                        const float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                        sc_th[j] += wi * relu;
                    }
#else
                    for (int j = 0; j < n_this_thread; ++j) {
                        const float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                        sc_th[j] += wi * relu;
                    }
#endif
                    kq_i += n_this_thread;
                }
            }
        }
        barrier(barrier_data);

        thread_local std::vector<int32_t> tl_aux;
        thread_local std::vector<int32_t> tl_sorted;
        thread_local std::vector<float>   tl_score_c;
        for (int iq = ith; iq < n_q; iq += nth) {
            float * score = score_all + (size_t)iq * n_k;
            const uint32_t * bmask = bm ? (const uint32_t *)((const char *)bm->data + iq * bm->nb[1]) : nullptr;
            if (bmask && n_k > n_top_k / group_size) {
                if ((int)tl_aux.size() < n_k) tl_aux.resize(n_k);
                int32_t * aux = tl_aux.data();
                for (int j = 0; j < n_k; ++j) {
                    if ((bmask[j >> 5] & (1u << (j & 31))) == 0) score[j] = -INFINITY;
                    aux[j] = j;
                }
                const int nneed = n_top_k / group_size;
                std::nth_element(aux, aux + nneed, aux + n_k,
                    [score](int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                auto result = (int *)((char *)dst->data + dst->nb[1] * iq);
                for (int j = 0; j < nneed; ++j) {
                    for (int kk = 0; kk < group_size; ++kk) result[group_size * j + kk] = aux[j] * group_size + kk;
                }
                const uint32_t * extra = bmask + (n_k + 31) / 32;
                for (int kk = 0; kk < group_size - 1; ++kk) result[group_size * nneed + kk] = (int)extra[kk];
                continue;
            }
            if ((int)tl_sorted.size() < n_kv) tl_sorted.resize(n_kv);
            int32_t * sorted = tl_sorted.data();
            if (m->type == GGML_TYPE_F16 && group_size > 1) {
                const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                auto row  = (const uint16_t *)((const char *)m->data + iq * m->nb[1]);
                auto frow = (const ggml_half *)row;
                int first_visible = 0;
                for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                if (first_visible >= n_kv) {
                    for (int j = 0; j < n_top_k; ++j) sorted[j] = j;
                } else {
                    int last_visible = -1;
                    for (int j = first_visible + group_size - 1; j < n_kv; j += group_size) {
                        if (row[j] == 0) last_visible = j;
                    }
                    const int nhave = (last_visible + 1 - first_visible) / group_size;
                    const int nneed = n_top_k / group_size;
                    if (nhave <= nneed) {
                        for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(n_kv - 1, first_visible + j);
                    } else {
                        first_visible /= group_size;
                        if ((int)tl_aux.size() < nhave) tl_aux.resize(nhave);
                        int32_t * aux = tl_aux.data();
                        for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                        std::nth_element(aux, aux + nneed, aux + nhave,
                            [score](int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                        for (int j = 0; j < nneed; ++j) {
                            for (int kk = 0; kk < group_size; ++kk) sorted[group_size * j + kk] = group_size * aux[j] + kk;
                        }
                        int nin = nneed * group_size;
                        for (int j = (first_visible + nhave) * group_size; j < n_kv && nin < n_top_k; ++j) {
                            if (frow[j] == h_boost) sorted[nin++] = j;
                        }
                        int last_kv = n_kv - 1;
                        for (; nin < n_top_k; ++nin) sorted[nin] = last_kv--;
                    }
                }
            } else {
                if ((int)tl_score_c.size() < n_kv) tl_score_c.resize(n_kv);
                float * score_c = tl_score_c.data();
                iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                auto idx = (const int32_t *)c->data;
                for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                for (int j = 0; j < n_kv; ++j) sorted[j] = j;
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv,
                    [score_c](int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
            }
            std::memcpy((char *)dst->data + dst->nb[1] * iq, sorted, n_top_k * sizeof(int32_t));
        }
        return true;
    }

    auto kq = (float *)((char *)work_buffer + quantize_size*q->ne[2]);
    auto kq_th = kq + first*q->ne[1];
    auto score = kq + k->ne[1]*q->ne[1];
    auto score_th = score + first;
    auto score_c = c ? score + k->ne[1] : score;
    auto sorted = (int32_t *)(score_c + n_kv);
    auto idx_inf = sorted + n_kv;
    auto idx_aux = idx_inf + n_kv;
    auto counts  = idx_aux + n_kv;
    auto group_score = (float *)(counts + k_n_bucket);
    auto kept = (uint32_t *)(group_score + n_b);
    for (int iq = 0; iq < q->ne[2]; ++iq) {
        if (n_this_thread > 0) {
            auto this_q = q_data + iq*qnb2;
            auto this_w = (const float *)((const char *)w->data + w->nb[1]*iq);
            DataInfo info{kq_th, this_q, (size_t)n_this_thread, (size_t)row_size_q, 0, 1, nullptr, 0};
            mm.mul_mat_NxM(k->ne[0], (const char *)k->data + first*k->nb[1], k->nb[1], info, n_this_thread, q->ne[1]);
            if (!c) {
                iqk_indexer_mask_row(m, iq, first, n_this_thread, score_th);
            } else {
                for (int j = 0; j < n_this_thread; ++j) score_th[j] = 0.0f;
            }
            auto kq_i = kq_th;
            for (int i = 0; i < int(q->ne[1]); ++i) {
                float wi = this_w[i];
                for (int j = 0; j < n_this_thread; ++j) {
                    float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                    score_th[j] += wi * relu;
                }
                kq_i += n_this_thread;
            }
        }
        barrier(barrier_data);
        if (select_groups) {
            for (int b = ith; b < n_b; b += nth) {
                const float * s = score + b*group_size;
                float mx = -INFINITY;
                for (int i = 0; i < group_size; ++i) {
                    mx = fmaxf(mx, s[i]);
                }
                group_score[b] = mx;
            }
            barrier(barrier_data);
            if (ith == 0) {
                for (int b = n_b - 1; b >= 0; --b) {
                    if (group_score[b] > -INFINITY) {
                        group_score[b] = FLT_MAX;
                        break;
                    }
                }
                iqk_bucket_topk(n_b, n_top_k, group_score, sorted, idx_inf, k_n_bucket, counts, idx_aux);
                std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
            }
            if (top_k_out) {
                const int n_top_out = (int) top_k_out->ne[0];
                barrier(barrier_data);
                if (ith == 0) {
                    iqk_indexer_group_keep(n_kv, n_b, group_size, n_top_k, sorted, score, kept);
                    iqk_bucket_topk(n_kv, n_top_out, score, sorted, idx_inf, k_n_bucket, counts, idx_aux);
                    std::memcpy((char *)top_k_out->data + top_k_out->nb[1]*iq, sorted, n_top_out*sizeof(int32_t));
                }
            }
            if (iq + 1 < q->ne[2]) {
                barrier(barrier_data);
            }
            continue;
        }
        auto bmask = c && bm ? (const uint32_t *)((const char *)bm->data + iq*bm->nb[1]) : nullptr;
        if (bmask && k->ne[1] > n_top_k/group_size) {
            if (ith == 0) {
                auto aux = (int *)score_c;
                for (int j = 0; j < int(k->ne[1]); ++j) {
                    if ((bmask[j >> 5] & (1u << (j & 31))) == 0) score[j] = -INFINITY;
                    aux[j] = j;
                }
                int nneed = n_top_k / group_size;
                std::nth_element(aux, aux + nneed, aux + k->ne[1], [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                for (int j = 0; j < nneed; ++j) {
                    for (int k = 0; k < group_size; ++k) result[group_size*j + k] = aux[j]*group_size + k;
                }
                auto extra = bmask + (k->ne[1] + 31)/32;
                for (int k = 0; k < group_size-1; ++k) result[group_size*nneed + k] = extra[k];
            }
            if (iq + 1 < q->ne[2]) {
                barrier(barrier_data);
            }
            continue;
        }
        if (ith == 0) {
            bool done = false;
            if (c) {
                if (m->type == GGML_TYPE_F16 && group_size > 1) {
                    const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                    auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                    auto frow = (const ggml_half *)row;
                    int first_visible = 0;
                    for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                    if (first_visible >= n_kv) {
                        for (int j = 0; j < n_top_k; ++j) sorted[j] = j;
                    } else {
                        int last_visible = -1;
                        for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                            if (row[j] == 0) last_visible = j;
                        }
                        int nhave = (last_visible + 1 - first_visible) / group_size;
                        int nneed = n_top_k / group_size;
                        if (nhave <= nneed) {
                            for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(n_kv - 1, first_visible + j);
                        } else {
                            GGML_ASSERT(nneed <= k->ne[1]);
                            first_visible /= group_size;
                            auto aux = (int *)score_c;
                            for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                            //std::nth_element is slightly faster than std::partial_sort. Leaving it here commented out so we remember we tried.
                            //std::partial_sort(aux, aux + nneed, aux + std::min<int>(k->ne[1], nhave+1), [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            std::nth_element(aux, aux + nneed, aux + nhave, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            for (int j = 0; j < nneed; ++j) {
                                for (int k = 0; k < group_size; ++k) sorted[group_size*j + k] = group_size*aux[j] + k;
                            }
                            int nin = nneed*group_size;
                            for (int j = (first_visible + nhave)*group_size; j < n_kv && nin < n_top_k; ++j) {
                                if (frow[j] == h_boost) sorted[nin++] = j;
                            }
                            int last_kv = n_kv - 1;
                            for (; nin < n_top_k; ++nin) sorted[nin] = last_kv--;
                        }
                    }
                    done = true;
                } else {
                    iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                    auto idx = (const int32_t *)c->data;
                    for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                }
            }
            if (!done) {
                iqk_bucket_topk(n_kv, n_top_k, score_c, sorted, idx_inf, k_n_bucket, counts, idx_aux);
            }
            std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
        }
        if (iq + 1 < q->ne[2]) {
            barrier(barrier_data);
        }
    }

    return true;
}

#else  // IQK_IMPLEMENT

#include "ggml-impl.h"

extern "C" IQK_API void iqk_set_dyn_chunk_ctr(void *) {}

extern "C" IQK_API bool iqk_mul_mat(int, long, long, long, int, const void *, long, int, const void *, long, float *, long, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_4d(long /*Nx*/, long /*Ny*/, long /*ne00*/,
        long /*ne02*/, long /*ne03*/, long /*ne12*/, long /*ne13*/,
        long /*nb02*/, long /*nb03*/, long /*nb12*/, long /*nb13*/, long /*nb2*/, long /*nb3*/,
        int /*typeA*/, const void * /*A*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*stride_C*/, int /*ith*/, int /*nth*/, const iqk_exact_cols * /*aec*/) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long, long, long, int, int, const void *, long, int, const void *, long, float *, long, long,
        const void *, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long /*Nx*/, long /*Ny*/, long /*ne00*/, int /*ne11*/, int /*unary_op*/,
        int /*typeA*/, const void * /*Aup*/, const void * /*Agate*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*nb1*/, long /*nb2*/, const void * /*vrow_mapping*/, float,
        float, float, int /*ith*/, int /*nth*/, const iqk_exact_cols *, const iqk_exact_cols *) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

bool iqk_fused_delta_net(int, int, int, int, int, int,
        size_t, size_t, size_t,
        const float *, const float *, const float *, const float *, const float *,
        const float *, float *, float *, float *, int, int, int) {
    return false;
}

extern "C" IQK_API size_t iqk_deltalog_bytes(int, int, int) { return 0; }
extern "C" IQK_API void   iqk_deltalog_init(void *, int, int, int) {}
extern "C" IQK_API void   iqk_deltalog_flush_layer(void *) {}
extern "C" IQK_API void   iqk_deltalog_reset_layer(void *) {}

bool iqk_indexer_topk(struct ggml_tensor *, void *, barrier_t, void *, int, int) {
    return false;
}

size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor *, int) {
    return 0;
}

#endif
