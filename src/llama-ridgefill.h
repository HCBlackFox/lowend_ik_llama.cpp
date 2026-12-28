#pragma once

#include "ggml.h"

#include <cstdint>

// RidgeFill (arXiv:2611.09709) for lowend_ik_llama.cpp (Qwen4Exp hybrid GDN + MoE):
//
// Runtime mode (opt-in via GGML_RIDGEFILL_PATH):
//   - On prefix prefill ubatches (n_outputs == 0, n_tokens >= GGML_RIDGEFILL_MIN_UB),
//     layers [0, split) run the normal graph.
//   - At layer `split`, h_S (post-hc_attn_mix hidden state, [n_embd, n_tokens]) is captured.
//   - For upper layers [split, n_layer_end), a calibrated int8 ridge map W_il predicts each
//     layer's attention/DeltaNet input from h_S, writing only its KV / QSA / DeltaNet / PLE
//     cache state while skipping attention output, HC combine, and the entire MoE FFN.
//   - Output-producing ubatches, decode, and MTP use the normal graph with the
//     approximate prefix state. This can affect logits and generated text.
//
// Calibration mode (opt-in via GGML_RIDGEFILL_CAL=1):
//   - Captures streaming normal equations (X^T X, X^T Y_il) during an exact prefill pass
//     and solves closed-form ridge regression via Cholesky at process exit, writing a
//     compact int8 projector file to GGML_RIDGEFILL_CAL_OUT (default: qwen4_ridgefill.bin).

bool    llama_ridgefill_is_enabled();
bool    llama_ridgefill_cal_enabled();
int32_t llama_ridgefill_split_layer(int32_t n_layer_end);
int32_t llama_ridgefill_min_ub();

bool llama_ridgefill_should_fill_ubatch(
        bool    is_mtp,
        int32_t n_tokens,
        int32_t n_outputs,
        int32_t n_embd,
        int32_t n_layer_end);

// Predicts layer `il` sequence-mixer input [n_embd, n_tokens] from h_S [n_embd, n_tokens]
// using the loaded int8 per-row-scaled ridge projector W_il * h_S + b_il.
ggml_tensor * llama_ridgefill_build_project(
        ggml_context * ctx0,
        ggml_tensor  * h_S,
        int32_t        il);

// In-place zero-modification calibration observer tapped right after hc_attn_mix.
ggml_tensor * llama_ridgefill_build_cal_tap(
        ggml_context * ctx0,
        ggml_tensor  * cur,
        int32_t        il,
        int32_t        split_layer,
        int32_t        n_layer_end);
