#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fast cached-int checks (zero call_once/syscall overhead on hot path; ThinLTO-inlined).
int  ggml_exfold_is_enabled(void);
int  ggml_exfold_cal_enabled(void);
int  ggml_exfold_base_enabled(void);
int  ggml_base_cal_enabled(void);

// Captures full [E, nt] router probabilities/logits (for 2 <= nt <= 16) before ggml_gallocr
// can reuse the buffer, enabling BASE backfill (arXiv:2609.36222v1).
void ggml_exfold_capture_probs(const struct ggml_tensor * probs);
void ggml_exfold_capture_logits(const struct ggml_tensor * logits);

// Optional per-ubatch token protection mask for absolute Head+Tail+Control PP protection (arXiv:2610.22454).
// prot_mask[t] != 0 marks token t as 100% exact (keeps all K experts). NULL/0 clears the mask.
void ggml_exfold_set_pp_mask(const uint8_t * prot_mask, int nt);

// Runtime ExFold / BASE: rewrites selected_experts (ids) and normalized weights in-place
// before GGML_OP_MOE_FUSED_UP_GATE runs. Must be called by thread 0 only, followed by ggml_barrier().
void ggml_exfold_apply(const struct ggml_tensor * up_exps,
                       const struct ggml_tensor * cur_z,
                       struct ggml_tensor       * ids,
                       struct ggml_tensor       * weights);

// ExFold calibration observer: called by all threads right before GGML_OP_MUL_MULTI_ADD.
void ggml_exfold_cal_observe(const struct ggml_tensor * mmad_tensor, int ith, int nth);

// Full BASE (PCA-128 ridge) calibration hooks:
//   - prep/work called around GGML_OP_MOE_FUSED_UP_GATE (captures normalized z / projects onto PCA basis)
//   - on_output called right before GGML_OP_MUL_MULTI_ADD (accumulates per-expert ridge sufficient stats)
void ggml_base_cal_on_input_prep(const struct ggml_tensor * up_exps,
                                 const struct ggml_tensor * cur_z);
void ggml_base_cal_on_input_work(const struct ggml_tensor * up_exps,
                                 int ith, int nth);
void ggml_base_cal_on_output(const struct ggml_tensor * mmad_tensor,
                             int ith, int nth);

#ifdef __cplusplus
}
#endif
