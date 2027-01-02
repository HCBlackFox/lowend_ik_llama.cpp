# BASE (Batch-Aware Selection of Experts, `arXiv:2609.36222v1`) & MoE Exploration Notes

Opt-in **Full BASE (PCA-128 Ridge)** + **Adaptive Energy-Floor BASE (TG & PP)** implemented in [`ggml/src/ggml-exfold.h`](../ggml/src/ggml-exfold.h), [`ggml/src/ggml-exfold.cpp`](../ggml/src/ggml-exfold.cpp), and [`ggml/src/ggml.c`](../ggml/src/ggml.c), with a pre-calibrated Qwen4-35B-A3B sidecar at [`lowend/calibration/qwen4_base_r128.bin`](calibration/qwen4_base_r128.bin) (`40.04 MiB`). Disabled by default (`-Base` in launchers).

---

## 1. Architecture & Calibration

### Full BASE PCA-128 Ridge Predictor (`qwen4_base_r128.bin`, `40.04 MiB`)
- **Two-pass CPU streaming calibration (49,155 diverse tokens, avg 1,536 routed hits/expert):**
  - **Pass 1 (`GGML_BASE_CAL_PCA_OUT`):** Lock-free per-layer normalized input covariance of $\bar{z} = z / \|z\|_2$ (`640 MiB` RAM) → top-128 PCA basis $U_\ell, \mu_\ell$ (`56.3%` avg variance explained).
  - **Pass 2 (`GGML_BASE_CAL_PCA_IN` + `GGML_BASE_CAL_STATS_OUT`):** Single-pass per-`(layer, expert)` centered `128×128` ridge sufficient statistics for $y = \log(\|E_u(z)\|_2^2 + 10^{-12})$ (`660 MiB` RAM).
  - **Offline GCV Ridge + Smearing Bias Correction + Fold:** Picks per-expert $\lambda \in [10^{-4}, 10^2]$ via GCV, applies log-normal smearing correction ($\Delta b_u = \frac{1}{2}\hat{\sigma}_u^2$), and folds back to `d=2048` ($a_u = U_\ell^\top \tilde{a}_u$ in FP16, $b_u^{\text{final}} = b_u - a_u^\top \mu_\ell$ in FP32).
  - **Fit quality:** **`avg R² = 0.7664`** (median `0.7733`; Layer 0 = `0.893`, Layer 39 = `0.851`; `med λ = 0.10`; `avg bias +0.035`; `312/10,240` rare-expert static fallbacks).
- **Runtime inference:** Evaluates $\hat{s}_u(z_t) = a_u^\top \bar{z}_t + b_u$ via AVX2+F16C `dot_f16_f32_avx2`, feeding $\hat{e}_u(z_t) = \exp(\hat{s}_u(z_t))$ into:
  - **Adaptive BASE-TG (`GGML_EXFOLD_BASE_ENERGY_TG`, `2 <= nt <= 16`):** Locks token 0's `K` experts (`EXACT_T0=1`), adds remaining active experts in descending $D_u = \sum_t w_{t,u}^2 \hat{e}_u(z_t)$ until `kept_energy >= E_TG * total_energy` (clamped to `[MIN_M .. D_TG]`), then backfills omitted slots from the active pool using original top-K denominator (zero extra expert fetches).
  - **Adaptive BASE-PP (`GGML_EXFOLD_BASE_ENERGY_PP`, `nt > 16`):** Protects first/last `PP_PROTECT` tokens per microbatch, keeps per-token minimum `k ∈ [MIN_K .. MAX_K]` capturing `>= E_PP * sum(w^2 * e_hat)`.
  - **Edge-layer protection (`MIN_LAYER=4, MAX_LAYER=35`):** Keeps layers `0..3` & `36..39` 100% exact (eliminates all `+9%` ΔPPL tail spikes).

### Usage
```powershell
# Desktop / Laptop opt-in adaptive Full BASE (E_TG=0.97, E_PP=0.85, L4..35, PP_PROTECT=16)
.\lowend\run_desktop.ps1 -ModelPath "C:\path\to\model.gguf" -Base
.\lowend\run_laptop.ps1  -ModelPath "D:\path\to\epack-model.gguf" -Base
```

---

## 2. Verified Desktop Benchmarks (i7-9700KF, DDR4-2800 / 70W TDP, `-t 7 -tb 7 -td 6`)

### A. Adaptive BASE-TG (`nt=6` Held-Out Full-248K-Vocab KL & Real Desktop TG Speed, Exact PP)
Held-out `build_qwen4exp.cpp` + `lowend/PP_RESEARCH.md` (`48` wave-ends, `n_probs=256`):

| Config | Top-1 (48) | MeanKL | MedKL | p95KL | **ΔPPL** | Cold | Prose | Code | **Avg TG** | Code Acc | Unique Experts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Exact** | **100.0%** | `0.0000` | `0.0000` | `0.0000` | `+0.00%` | 16.46 | 18.48 | 21.20 | **18.72 t/s** | 76.5% | `0.0%` |
| **`BASE_TG_E97_L4_35`** *(default `-Base`)* | 93.8% | **`0.0644`** | **`0.0214`** | `0.2481` | **`+0.75%`** | **18.37** | 18.04 | **22.36** | **`19.59` (+4.6%)** | **`76.6%`** | **`14.66 → 12.76 (-13.0%)`** |
| `BASE_TG_E95_L4_35` | 91.7% | `0.0675` | `0.0275` | **`0.2195`** | **`-1.04%`** | 17.45 | 17.12 | 21.86 | `18.81` (+0.5%) | 69.2% | `14.61 → 12.06 (-17.5%)` |
| **`BASE_TG_E92_L4_35`** | 93.8% | `0.1094` | `0.0547` | `0.3204` | **`-0.33%`** | **18.51** | 18.09 | **22.99** | **`19.86` (+6.1%)** | 70.7% | **`15.11 → 11.30 (-25.2%)`** |
| `BASE_TG_E95_L0_39` *(no edge prot)* | 95.8% | `0.0931` | `0.0361` | `0.3067` | `+9.37%` | — | — | — | — | — | — |

### B. Fixed-Budget Full BASE vs BASE-Lite (Static `h_e`) Ablation (`nt=6`, Exact PP)
| Config | Top-1 (48) | MeanKL | MedKL | p95KL | Avg TG | Unique Experts |
|---|---:|---:|---:|---:|---:|---|
| `BASE-Lite M=24` *(static norm)* | 89.6% | `0.1508` | `0.0329` | `0.6891` | `20.48` *(vs 18.63)* | — |
| `FullBASE M=24` (`L0..39`) | **`97.9%`** | **`0.0819`** (`-46%`) | **`0.0159`** (`-52%`) | `0.3843` | `19.24` *(vs 18.44)* | `15.44 → 15.12 (-2.1%)` |
| `BASE-Lite M=20` *(static norm)* | 93.8% | `0.2357` | `0.0460` | `0.8281` | `20.77` *(vs 18.63)* | `16.33 → 14.99 (-8.2%)` |
| `FullBASE M=20_L4_35` | `95.8%` | `0.0959` (`-59%`) | `0.0282` | `0.4095` | `19.11` (`Code 22.00 +7.5%`) | `15.31 → 14.54 (-5.0%)` |
| `FullBASE M=20_drop` | `91.7%` | `0.1242` | `0.0283` | `0.4137` | — | *(Backfill > Drop on Full BASE)* |
| `ExFold_TG18` *(ref)* | `85.4%` | `0.3534` | — | — | — | — |

### C. Adaptive BASE-PP vs `ExFold_PP4` (`-b 512 -ub 512`, 3K Held-Out PP, 64 Exact TG Steps, `PP_PROTECT=16`)
| Config (`PP_PROTECT=16`) | PP (t/s) | Gain | Top-1 (64) | MeanKL | MedKL | p95KL | **ΔPPL** (`n=62`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact** | `86.96` | `+0.0%` | **100.0%** | `0.0000` | `0.0000` | `0.0000` | `+0.00%` |
| `BASE_PP_E97_L4_35` | `87.60` | `+0.7%` | **95.3%** (61/64) | **`0.0176`** | `0.0000` | `0.0665` | `+1.55%` |
| `BASE_PP_E95_L4_35` | `89.05` | `+2.4%` | 93.8% (60/64) | `0.0222` | `0.0000` | `0.0918` | `+1.31%` |
| `BASE_PP_E95_L0_39` *(avg k=6.41)* | `89.34` | `+2.7%` | **95.3%** (61/64) | `0.0182` | `0.0001` | `0.0680` | `+2.28%` |
| `BASE_PP_E90_L4_35` | `90.83` | `+4.5%` | 90.6% (58/64) | `0.0270` | `0.0000` | `0.1045` | **`+0.32%`** |
| **`BASE_PP_E85_L4_35`** *(default `-Base`)* | **`92.07`** | **`+5.9%`** | **93.8%** (60/64) | **`0.0390`** | `0.0001` | `0.1626` | **`+1.06%`** |
| **`ExFold_PP4_ref`** *(all 40L)* | **`96.61`** | **`+11.1%`** | 92.2% (59/64) | `0.0653` | `0.0001` | `0.2012` | **`+0.79%`** |

**Key Takeaways:**
- PCA-128 Full BASE cuts KL roughly **in half (`-46%` to `-59%`)** vs static BASE-Lite.
- **Edge-layer protection (`L4..35`)** is mandatory for TG — it completely eliminated `+9%` ΔPPL spikes across `M=20`, `M=18`, and `E=0.95`.
- **Adaptive Energy-Floor TG (`E=0.97, L4..35`)** strictly dominates fixed `M=20`: cuts **2.6× more unique experts (`-13.0%` vs `-5.0%`)**, lowers `MeanKL` by `33%` (`0.0644`) & `p95KL` by `39%` (`0.2481`), keeps identical Code MTP acceptance (`76.6%` vs `76.5%`), and scales even harder on 16 GB NVMe laptops where skipped experts avoid SSD reads.
- **`GGML_EXFOLD_PP_PROTECT=16`** cut `ExFold_PP4` KL by **3×** (`0.211 → 0.0653`, `ΔPPL +0.79%`) and is now enabled by default for `-ExFold` and `-Base`.

### D. B1 Head+Tail+Control Protected Adaptive BASE-PP (`arXiv:2610.22454`, Laptop Ryzen 7 5700U 16 GB)
Replacing per-ubatch `PP_PROTECT=16` with absolute-position **Head (`GGML_EXFOLD_PP_HEAD=32`) + Tail (`GGML_EXFOLD_PP_TAIL=32` before logits) + Control-Token (`GGML_EXFOLD_PP_CTRL=1`, `[t-1..t+2]` around `<|im_start|>`/`<|im_end|>`)**, separate PP layer range (`GGML_EXFOLD_PP_MIN_LAYER` / `GGML_EXFOLD_PP_MAX_LAYER`), and optional unprotected batch expert pool cap (`GGML_EXFOLD_BASE_PP_D`):

#### Held-Out 3,007-Token C++ Code (`build_qwen4exp.cpp`, 64-token teacher-forced `n_probs=256`, full vocab) & 2,788-Token 3-Needle QA
| Config | Code PP (3,007t) | vs Exact | Top-1 (64) | MeanKL | MedKL | p95KL | 3-Needle QA |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact** | `76.21 t/s` | `+0.0%` | **64/64** (100.0%) | `0.0000` | `0.0000` | `0.0000` | `3/3` |
| `BASE_OLD` (`E=0.85, L4..35, prot=16`) | `78.47 t/s` | `+3.0%` | 59/64 (92.2%) | `0.0590` | `0.0001` | `0.3289` | `3/3` |
| **`-Base` B1 Balanced** (`E=0.72, k=1..8, L2..37, Head32/Tail32/Ctrl`) | **`95.82 t/s`** | **`+25.7%`** | **62/64 (96.9%)** | **`0.0222`** *(2.66× lower)* | `0.0002` | **`0.1471`** *(2.24× lower)* | **`3/3`** |
| **`-Base -Fast` B1** (`E=0.50, k=1..6, D=80, L1..38, Q7=1`) | **`104.80 t/s`** | **`+37.5%`** | 58/64 (90.6%) | `0.1188` | `0.0008` | `0.5782` | **`3/3`** |
| `B1_MAX` (`E=0.45, k=1..5, D=64, L1..38, Q7=1`) | **`108.60 t/s`** | **`+42.5%`** | 57/64 (89.1%) | `0.1146` | `0.0017` | `0.7622` | **`3/3`** |

*Ablation note:* Turning on ExFold `s*` scalar folding inside `BASE-PP` (`GGML_EXFOLD_BASE_PP_FOLD=1`) degraded `MeanKL` (`0.645 → 1.049`) and `ΔPPL` (`+1.5% → +77%`) on `qwen4_epack`, so `GGML_EXFOLD_BASE_PP_FOLD=0` is kept default.

#### Official 7-Prompt Laptop Suite (`9,166` PP tok + `896` TG tok, Ryzen 7 5700U 16 GB, `DIO=1`)
| Mode | `pp2k` Cold / Warm | `pp_code` / `qa2k` | **Comb. 4× PP** | `tg128` / `tg512` / `tg256` | **Comb. TG** | Peak Commit | `QA` |
|---|---:|---:|---:|---:|---:|---:|---|
| Default Lossless (`5c19b264`) | `72.91` / `94.89` | `71.44` / `75.61` | `77.89 t/s` | `18.34` / `18.77` / `16.92` | `18.14 t/s` | `834.6 MiB` | Pass |
| Old `-Base` (`E=0.85, L4..35`) | `88.52` / `100.52` | `86.44` / `88.06` | `90.72 t/s` | `19.18` / `18.57` / `16.96` | `18.16 t/s` | `875.3 MiB` | Pass |
| **NEW `-Base` (B1 Balanced)** | **`94.12` / `103.84`** | **`95.26` / `97.26`** | **`97.53 t/s` (+25.2%)** | **`20.38` / `19.19` / `17.94`** | **`18.97 t/s` (+4.5%)** | `876.1 MiB` | **Pass** |
| **NEW `-Base -Fast` (B1 Fast)** | **`105.75` / `117.73`** | **`106.46` / `114.80`** | **`110.90 t/s` (+42.4%)** | **`19.32` / `20.25` / `18.45`** | **`19.57 t/s` (+7.9%)** | `875.4 MiB` | **Pass** |

### E. BASE v2: Sensitivity-Calibrated Per-Layer `E_PP[40]` + `D_PP[40]`, Pre-`ffn_shexp` Early-Load Overlap & Residency-Aware TG (`P3_RES_ONLY`)
1. **Restored Pre-`ffn_shexp` Early-Load Overlap (`56fbfb07`):** Hoisted `ggml_exfold_apply()` + `ggml_moe_early_load_prepare_t0()` into fused `SUM_ROWS+DIV` (`iqk_sumrows_div`) / `DIV` right before `ffn_shexp` (`0-ULP` identical to late `MOE_FUSED_UP_GATE` application; verified identical SHA-256 on 2K & 14K prompts; flipped `EARLY_LOAD=3` from `-2.8%` behind `mode=2` to `+1.6%` ahead on 14K `-Base` TG, `+12.4%` vs `mode=0`).
2. **Per-Layer Prefill Sensitivity Map (`build_qwen4exp.cpp`, 2,048 PP + 48 teacher-forced exact `n_probs=256`, `E=0.45`):**
   - **95× depth sensitivity gradient (reverse of TG):** `L6..11` (`0.01048 KL/L`) and `L0..1` (`0.00485 KL/L`) + `L12..19` (`0.00359 KL/L`) form the representation core, while `L28..33` (`0.00038`), `L34..37` (`0.00019`, `48/48` Top-1), and `L38..39` (`0.00011`, `48/48` Top-1) are `27×–95×` less sensitive during prefill when `Tail32` protects prediction tokens.
   - **QSA vs. DeltaNet asymmetry (`3.22×`):** Matched 7-layer `QSA_MID7` (`7,11,15,19,23,27,31`) showed `0.00483 KL/L` vs. adjacent `DN_MID7` (`6,10,14,18,22,26,30`) `0.00150 KL/L`.
3. **Joint Per-Layer `E_PP[40]` + `D_PP[40]` Schedules (`GGML_EXFOLD_BASE_ENERGY_PP_LAYERS` / `GGML_EXFOLD_BASE_PP_D_LAYERS`):**

| Config (`Head32/Tail32/Ctrl`, 2K C++ + 2.2K 3-Needle) | Code PP | QA PP | `avgK` | Top-1 (48) | **MeanKL** | p95KL | **ΔPPL** | 3-Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_B1_BAL72` *(old `-Base`)* | 73.93 | 64.10 | 3.40 | 46/48 (95.8%) | 0.0262 | 0.1007 | +2.00% | 3/3 |
| **`V2_BAL_D`** *(new `-Base`, `Q7=0`)* | **74.60** | **79.02** *(+23%)* | **2.77** | **46/48 (95.8%)** | **`0.0196`** *(-25%)* | 0.1420 | +3.03% | **3/3** |
| `REF_B1_FAST50` *(old `-Base -Fast`)* | 85.33 | 86.10 | 2.05 | 45/48 (93.8%) | 0.0456 | 0.2389 | +9.75% | 3/3 |
| **`V2_FAST`** *(new `-Base -Fast`, `Q7=1`)* | **83.26** | **87.51** | **2.20** | **46/48 (95.8%)** | **`0.0318`** *(-30%)* | **0.2024** | **`+3.08%`** *(3.2× better)* | **3/3** |

   - Real `run_laptop.ps1` 14,035-token sparse-QSA PP jumped **`78.16 → 87.20–89.65 t/s` (`+11.6–14.7%`)** over old B1 `-Base` even under active browser load.
4. **Residency-Aware TG (`P3_RES_ONLY`: `decay=1.00, missP=0.35, missF=0.05`, default on 16 GB laptop `-Base`):**
   - Audited over `32 × nt=6` held-out C++ waves (`t=5` worst-case draft, `-c 32768`, Exact PP): **`P3_RES_ONLY` beat `P3_OFF`** on Top-1 (**`32/32 = 100.0%`** vs `30/32 = 93.8%`), MeanKL (**`0.0213`** vs `0.0255`, `-16%`), and p95KL (**`0.0886`** vs `0.0990`), while staying **0-ULP identical** whenever all experts are resident. Positional decay `< 1.0` (`0.85`/`0.80`) was rejected because it nearly tripled `t=5` tail `p95KL` (`0.0886 → 0.2471/0.3181`).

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
3. Upfront last-token attention probing breaks chunked CPU prefill (`-ub 128..512`) and multi-turn prompt caching.
