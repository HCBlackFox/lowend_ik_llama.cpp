# BASE (Batch-Aware Selection of Experts, `arXiv:2609.36222v1`) & MoE Exploration Notes

Opt-in decode-only (`2 <= nt <= 16` MTP verify wave) MoE expert-budget selector with **100% Exact Prefill**, implemented in [`ggml/src/ggml-exfold.h`](../ggml/src/ggml-exfold.h), [`ggml/src/ggml-exfold.cpp`](../ggml/src/ggml-exfold.cpp), and [`ggml/src/ggml.c`](../ggml/src/ggml.c). Disabled by default (`GGML_EXFOLD_BASE=0`).

---

## 1. Architecture & Implementation

### BASE-Lite (Static Per-Expert Norm, `GGML_EXFOLD_BASE=1`)
1. **Router-Logit Capture (`ggml/src/ggml.c`):** Captures full `[E, nt]` pre-softmax router logits right before `iqk_topk_moe` (and fallback `GGML_OP_ARGSORT` / `ARGSORT_THRESH`) into a small `16 × 512` buffer before `ggml_gallocr` can reuse it.
2. **Additive Removal-Cost Selection (`ggml_exfold_apply`):**
   - Scores each active expert across the verify wave by $D_u = \sum_{t, u \in R_t} \gamma^t w_{t,u}^2 h_u^2$ (reusing calibrated $h_u$ from `qwen4_exfold.bin`, or table-free $h_u = 1$).
   - Optionally locks token 0's `K` experts (`GGML_EXFOLD_EXACT_T0=1`), then keeps the top-$M$ (`GGML_EXFOLD_D_TG=M`) active experts.
   - If the wave's natural unique expert count is already $\le M$, exits immediately (100% exact).
3. **Original-Denominator Backfill (`GGML_EXFOLD_BASE_FILL=1`):**
   - For any token slot routed to an omitted expert, backfills from the token's highest-probability *unused* expert already in the retained active pool $A_\ell$ (zero extra expert weight fetches from RAM/NVMe), weighted by $p_{t,v} / \sum_{j \in R_t} p_{t,j}$ (matching BASE §3.5).
   - Optional gated backfill threshold (`GGML_EXFOLD_BASE_FILL_THRESH`, default `0.0` = unconditional per paper) and edge-layer protection (`GGML_EXFOLD_MIN_LAYER` / `GGML_EXFOLD_MAX_LAYER`).

### Full BASE (Token-Dependent PCA-128 Ridge Predictor, `GGML_EXFOLD_BASE_PATH`)
Per BASE Table 2 (Qwen3-30B-A3B), static mean energy lags the token-dependent linear predictor by `-9.04` accuracy points (`64.46` vs `73.50`, vs `73.58` Oracle).

To fit all 40 layers × 256 experts (`d = 2048`) cleanly inside 32 GB CPU RAM without 160 GiB of per-expert `2048×2048` Gram matrices, we implement a **two-pass streaming PCA-128 ridge calibrator** + offline folding:
- **Pass 1 (`GGML_BASE_CAL_PCA_OUT=<cov.bin>`):** Accumulates lock-free per-layer normalized input covariance of $\bar{z} = z / \|z\|_2$ (`640 MiB` RAM) → `BCOV` → Python `eigh` extracts top-`r=128` basis $U_\ell \in \mathbb{R}^{r \times d}$ and mean $\mu_\ell$ → `BPCA` (`40 MiB`).
- **Pass 2 (`GGML_BASE_CAL_PCA_IN=<pca.bin>` + `GGML_BASE_CAL_STATS_OUT=<stats.bin>`):** Projects $p_t = U_\ell(\bar{z}_t - \mu_\ell)$ at `GGML_OP_MOE_FUSED_UP_GATE` and accumulates per-`(layer, expert)` centered `128×128` Gram & cross-moments for $y = \log(\|E_u(z_t)\|_2^2 + 10^{-12})$ at `GGML_OP_MUL_MULTI_ADD` (`660 MiB` RAM, single pass across all 40 layers) → `BSTA`.
- **Offline Solve & Fold:** Selects per-expert ridge $\lambda \in [10^{-4}, 10^2]$ (25 log-spaced points) via GCV, applies log-normal smearing bias correction ($\Delta b_u = \frac{1}{2}\hat{\sigma}_u^2$), and folds back to original `d=2048` space:
  $$a_u = U_\ell^\top \tilde{a}_u \in \mathbb{R}^{2048}, \qquad b_u^{\text{final}} = b_u - a_u^\top \mu_\ell$$
  stored as a `40.04 MiB` `BASE` v1 sidecar (`a_u` FP16 + `b_u` FP32).
- **Runtime Inference:** Evaluates $\hat{s}_u(z_t) = a_u^\top \bar{z}_t + b_u$ via AVX2+F16C `dot_f16_f32_avx2` only when `n_orig_uniq > M` and only for unlocked experts (`< 0.3 ms` total across 40 layers).

---

## 2. Measured BASE-Lite Results (Desktop i7-9700KF, DDR4-2800 / 70W TDP, Exact PP)

### Part 1: Full-248K-Vocab KL / ΔPPL / Top-1 on `nt=6` Verify Waves
Evaluated on 2 strictly held-out documents (`build_qwen4exp.cpp` + `lowend/PP_RESEARCH.md`), 1,024-token exact prefix followed by 24 consecutive `nt=6` waves (`288` BASE-decoded tokens, `48` scored wave-ends, MTP off, `GGML_TARGET_VOCAB_LIMIT=0`):

| Config | Mode | Top-1 (`48` wave-ends) | MeanKL | MedKL | p95KL | ΔPPL |
|---|---|---:|---:|---:|---:|---:|
| **Exact** | Baseline | **100.0%** (48/48) | `0.0000` | `0.0000` | `0.0000` | `+0.00%` |
| `BASE_M24` (Drop, Run 1) | Drop | **97.9%** (47/48) | `0.1511` | — | — | — |
| `BASE_M24` (Backfill) | Backfill | 89.6% (43/48) | `0.1508` | `0.0329` | `0.6891` | `+3.45%` |
| `BASE_M20_drop` | Drop | 93.8% (45/48) | `0.2035` | `0.0657` | `0.8839` | `+5.14%` |
| `BASE_M20` (Backfill) | Backfill | 93.8% (45/48) | `0.2357` | `0.0460` | `0.8281` | `+10.55%` |
| `BASE_M18` (Backfill) | Backfill | 93.8% (45/48) | `0.2912` | `0.0603` | `1.7997` | `+2.79%` |
| `BASE_M18_drop` | Drop | 91.7% (44/48) | `0.2733` | `0.0322` | `1.1222` | `-3.16%` |
| `ExFold_TG18` (ref) | Fold | 85.4% (41/48) | `0.3534` | — | — | — |

### Part 2: Desktop TG Speed & MTP Acceptance (`-t 7 -tb 7 -td 6`, `temp=0`, Exact PP)
Confirmed active backfill: `exfold[BASE-Lite]: calls=10000 uniq=16.33->14.99 (-8.2%) backfill=14257 drop=0`.

| Config | Cold (t/s) | Prose (t/s) | Code (t/s) | **Avg TG (t/s)** | Code MTP Acc |
|---|---:|---:|---:|---:|---:|
| **Exact** | 19.08 | 17.61 | 19.21 | **18.63** | 62.0% (137/221) |
| `BASE_M24` (Backfill) | 20.17 | 21.17 | 20.10 | **20.48 (+9.9%)** | 64.7% (143/221) |
| `BASE_M20` (Backfill) | 20.60 | 20.77 | 20.95 | **20.77 (+11.5%)** | 68.4% (143/209) |
| `BASE_M18` (Backfill) | 20.48 | 20.69 | 20.93 | **20.70 (+11.1%)** | 71.3% (149/209) |

### Honest Assessment (BASE-Lite vs Full BASE)
- BASE-Lite clearly beats ExFold D-mode on both TG quality (`93.8%` vs `85.4%` Top-1, `0.20–0.29` vs `0.35` MeanKL) and TG speed (`+11.5%` with 100% Exact PP and higher MTP acceptance).
- However, static-norm BASE-Lite still exhibits `6–10%` Top-1 flips and `+3%..+10.5%` ΔPPL on 256-expert `IQ3_XXS` — **not** near-lossless yet.
- **Next (in progress):** Full BASE PCA-128 ridge calibration (~45K diverse tokens) + benchmark comparing `FullBASE` (`layers 0..39` and edge-protected `layers 4..35`) against BASE-Lite and Exact.

---

## 3. Rejected / Archived Research Notes (Do Not Re-Implement)

### TreeWY 2-Branch Adaptive MTP Tree (`arXiv:2608.20961`) — Tested & Reverted
A complete, 0-ULP bit-exact 2-branch MTP tree (`DeltaLog` ancestor-chain recurrence + zero-copy commit, exact tree `SSM_CONV`, tree-aware `PLE` + dilated taps, QSA ancestor mask + KV compaction) was built and interleaved A/B/A/B tested on Desktop:
- **Broad Fork (`p1 < 0.85, p2 >= 0.08`):** Code **`-8.93%`** (`21.77 → 19.82 t/s`); `B1+B2` **`-13.77%`**.
- **Best-case Coin-Flip `B1-only` (`0` extra MTP passes, `0` Branch-A clipping):** Bio Prose **`-3.13%`** (even at `29.4%` Branch-B win rate), R-2R Prose **`-0.44%`**, Code **`-4.03%`**.
- **Root cause:** On a 256-expert top-8 MoE, sibling tokens `A1` and `B1` at the same position route to ~6–7 unshared experts per layer (~260 extra expert matrices streamed from DDR4), adding `~+18%` verify latency that outweighs even a ~29% Branch-B win rate.

### SPTS: Probe and Skip (`arXiv:2601.13155v3`) — Architectural Mismatch
Evaluated and skipped for Qwen4-35B-A3B on CPU:
1. 30 of 40 layers are recurrent Gated DeltaNet + Conv1D (no `q K^T` attention matrix to probe; skipping/dropping tokens corrupts Conv1D & DeltaNet state).
2. QSA already sparsifies the 10 attention layers (8K KV cache is only ~`173 MiB`).
3. Upfront last-token attention probing breaks chunked CPU prefill (`-ub 128..512`) and multi-turn prompt caching (permanently pruned tokens cannot answer follow-up turns).
