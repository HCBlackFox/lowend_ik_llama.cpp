#pragma once

#include "ggml.h"

#include <cstdint>

// RidgeFill v2 (arXiv:2611.09709) for lowend_ik_llama.cpp (Qwen4Exp hybrid GDN + MoE):
//
// Matches the paper's Qwen3.8-Flash-Next 4-stream hyper-connection design:
//   - Input X is all 4 Gated Residual streams entering split layer S (d_in = 4 * n_embd = 8192).
//   - Target Y_il for each late layer il > S is its post-hc_attn_mix sequence-mixer input (d_out = n_embd = 2048).
//   - Stored on disk as portable block-32 Q8_0 (RFIL v2) and repacked to native Q8_0_R8 at load time,
//     executed via ik_llama.cpp's AVX2 integer iqk_mul_mat (quantizing h_S once per ubatch across all late layers).
//   - Respects exact tail T (GGML_RIDGEFILL_TAIL, default 2048), optional exact head (GGML_RIDGEFILL_HEAD, default 0),
//     and minimum prompt length (GGML_RIDGEFILL_MIN_PROMPT).
//   - Also retains backwards-compatible RFIL v1 loading (d_in == n_embd, per-row int8) and adds
//     GGML_RIDGEFILL_EVAL_PATH for exact held-out relative L2 / cosine measurement.

bool    llama_ridgefill_is_enabled();
bool    llama_ridgefill_cal_enabled();
bool    llama_ridgefill_eval_enabled();
bool    llama_ridgefill_uses_4stream();
int32_t llama_ridgefill_split_layer(int32_t n_layer_end);
int32_t llama_ridgefill_min_ub();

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
        bool    all_same_seq);

// Quantizes split-layer 4-stream state [d_in, n_tokens] F32 ONCE per ubatch into vec_dot_type
// (Q8_2_X4 on AVX2) for reuse across all late layers il > split_layer.
ggml_tensor * llama_ridgefill_build_quantize(
        ggml_context * ctx0,
        ggml_tensor  * h_S_f32);

// Predicts layer `il` sequence-mixer input [n_embd, n_tokens] F32 from `h_S_rep` (quantized for v2,
// F32 for legacy v1) using `shape_ref` ([n_embd, n_tokens] F32) to carry the output shape.
ggml_tensor * llama_ridgefill_build_project(
        ggml_context * ctx0,
        ggml_tensor  * shape_ref,
        ggml_tensor  * h_S_rep,
        int32_t        il);

// In-place zero-modification calibration observer:
//   - At il == split_layer: captures 4-stream res_hc [4*n_embd, n_tokens] (X).
//   - At il >  split_layer: captures post-hc_attn_mix cur [n_embd, n_tokens] (Y_il).
ggml_tensor * llama_ridgefill_build_cal_tap(
        ggml_context * ctx0,
        ggml_tensor  * cur,
        int32_t        il,
        int32_t        split_layer,
        int32_t        n_layer_end);

// In-place zero-modification held-out evaluator (active when GGML_RIDGEFILL_EVAL_PATH is set).
ggml_tensor * llama_ridgefill_build_eval_tap(
        ggml_context * ctx0,
        ggml_tensor  * cur,
        int32_t        il,
        int32_t        split_layer,
        int32_t        n_layer_end);
