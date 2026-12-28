#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fast cached-int checks (zero call_once/syscall overhead on hot path; ThinLTO-inlined).
int  ggml_exfold_is_enabled(void);
int  ggml_exfold_cal_enabled(void);

// Runtime ExFold (P-mode and/or D-mode): rewrites selected_experts (ids) and normalized weights in-place
// before GGML_OP_MOE_FUSED_UP_GATE runs. Must be called by thread 0 only, followed by ggml_barrier().
void ggml_exfold_apply(const struct ggml_tensor * up_exps,
                       struct ggml_tensor       * ids,
                       struct ggml_tensor       * weights);

// Calibration observer: called by all threads right before GGML_OP_MUL_MULTI_ADD.
// Accumulates directed Gram statistics (C, U, V, cnt) for all co-activated expert pairs in each layer
// and writes the compact binary .exfold table at process exit.
void ggml_exfold_cal_observe(const struct ggml_tensor * mmad_tensor, int ith, int nth);

#ifdef __cplusplus
}
#endif
