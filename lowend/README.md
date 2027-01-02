# lowend_ik_llama.cpp

CPU-first optimization fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (base commit `91c0fc13`) focused on running large sparse MoE + hybrid Gated DeltaNet models — specifically **Qwen4-35B-A3B (`IQ3_XXS`)** — at high speed on **consumer AVX2 CPUs** (both 16 GB NVMe laptops and 32 GB DDR4 desktops) with zero AVX-512 / VNNI / GPU requirements.

Both Laptop and Desktop share the **exact same unified C++ source** on `main`; hardware-specific tuning lives in [`lowend/`](.) profile launchers.

---

## Key Optimizations Included

### 100% Lossless Core (Default)
- **HC Package 1** (`GGML_PP_HC_PAIR`, `GGML_PP_HC_PAIR_ALLOC`, `GGML_PP_HC_NORM_Q`, `GGML_PP_HC_UP_FUSE`, `GGML_PP_Q8_R8_OPT`): Fuses Qwen4 Hyper-Connection add + RMSNorm + inline `Q8_2` quantization and up-projections (`3613 -> 3532` graph nodes, `-8 MiB` compute buffer) plus optimized `Q8_0_R8` GEMM.
- **Dequant-Once `func_multi` AVX2 PP GEMM + PP Kernel Stack** (`GGML_DN_WY`, `GGML_PP_WY_PAIR`, `GGML_PP_SHARE_Q`, `GGML_PP_K45=7`, `GGML_PP_EH_2D`, `GGML_PP_FA_TAIL`, `GGML_KQUANT_DIRECT_PP`, `GGML_PP_MOE_SINGLE_PASS`): Eliminates redundant block dequantization across prompt tokens and skips unused prompt LM-head rows in `llama-server`.
- **DeltaLog24 (`GGML_DN_DELTALOG=24`)**: Deferred rank-1 FP32-exact DeltaNet recurrent checkpoint log for MTP speculative rollback (`-87%` per-step checkpoint RAM, 3.5–4.5× faster DeltaNet rollback).
- **3-Lever MTP Speculative Decoding** (`GGML_MTP_DYN_D2T`, `GGML_MTP_PROB`, `GGML_MTP_SURVIVAL`):
  - Zero-copy Dynamic-d2t (`32k/64k -> 16k` vocab slice on continuation drafts, `-25% to -51%` MTP draft time).
  - Stochastic draft temp calibration (`GGML_MTP_PROB=1`, `temp_scale=0.85`, `+4.8%` at `temp=1.0`).
  - Online survival depth stopping (`GGML_MTP_SURVIVAL=1` for 16 GB NVMe laptops; disabled on 32 GB Desktop RAM).
- **AVX2 SIMD Argmax (`GGML_PP_SIMD_ARGMAX=1`)**: 100% 0-ULP bit-exact NaN-safe / first-tie-preserving replacement for `std::max_element`.
- **Halved `IQ3_XXS` Single-`vpmaddwd` Kernel, Hoisted PLE Gather & Shared MoE LPT Schedule** (`e1563727`): Halved-grid `IQ3_XXS_R4` AVX2 dot kernel (avoiding transpose + stack spill through `m=8`), single graph-wide PLE embedding gather reused across PLE layers, and shared single-pass MoE LPT task schedule built once on thread 0.
- **SSD-LLaMA Contiguous Expert-Pack (`lowend/build_optimized_gguf.py --expert-pack`)**: Offline packs each `(layer, expert)` `[up | gate | down]` triplet contiguously on 4 KiB boundaries (zero-copy strided load, `-11.5 GiB` Private RAM, 1 sequential NVMe read instead of 3 scattered faults).
- **Windows Direct I/O v3 (`GGML_PP_MOE_DIO=1`)**: Overlapped async ring buffer for streaming cold experts directly off NVMe on 16 GB laptops without thrashing the OS file cache (disabled on 32 GB desktops).
- **Residency-Filtered MoE Early Load (`GGML_MOE_EARLY_LOAD=3`, default in `run_laptop.ps1`; `0` in C++)**: Probes active TG experts via `K32QueryWorkingSetEx`, reorders missing experts to run last (`ggml_moe_late_last`), defers `routed_out` behind `ffn_shexp` and hooks right after fused `iqk_topk_moe` (`7f8cf878`) so reads start before `ffn_shexp`, and dispatches one batched `PrefetchVirtualMemory` call per layer on 2 `BELOW_NORMAL` background threads with stale-queue dropping (`queue = 39–49 µs`, `call = 0.69–3.20 ms`, `4.3×` faster than `mode=2`). Verified **100% 0-ULP bit-exact** (`0 MiB` extra Commit RAM): **`+6.5%` TG idle** on Default Lossless (`18.08 → 19.25 t/s`), **`+5.1%` TG idle** on `-Base` (`18.49 → 19.43 t/s`), and **`+39.9%` to `+50.2%` TG** under tight RAM / 32k-ctx pressure (disabled by default in C++ so 32 GB desktops stay untouched).
- **Long-Context Sparse QSA Optimization Stack (`7f8cf878`)**: 100% lossless acceleration for Qwen4's 10 sparse QSA layers (`n_kv ≥ 6,240`):
  - **Sparse FA (`iqk_flash_attn.cpp`)**: 8-core Split-K over `(token, kv_head, 256-row chunk)` for MTP TG (`2 ≤ neq1 < nth`, eliminating `2–4×` core starvation & `2.26 MB` L3 spill; **`2.59×` faster** `30.7 → 11.9 ms`, barrier wait `3.42 → 0.15 ms`), plus **4-token Intersection Batching (`nq = 32`)** with L2-resident `138 KB` gather chunks and zero-copy contiguous `≥32`-cell runs for PP (**`2.32×` faster** `2,975 → 1,281 ms`/ubatch).
  - **QSA Indexer (`iqk_mul_mat.cpp`)**: Repacks `Q8_0 → Q8_0_R8` once per layer + batches 4 PP tokens (`16` Q heads) with `bmask` skip (**`1.32×`** PP), and runs a single batched K-cache pass + parallel per-token `nth_element` for MTP TG (**`2.04×`** TG).
  - **`MASK_TO_IDX` Radix Sort (`ggml.c`)**: Replaces MSVCRT `qsort` with L1D-resident 2/3-pass 8-bit LSD radix sort (**`8.7×`** PP `183 → 21 ms`, **`11.4×`** TG `5.36 → 0.47 ms`, 0-ULP).
- **Full 248K Target Vocab Default + Persistent Slot Caching (`f522a93e`)**: Keeps the full 248k LM head enabled by default (`GGML_TARGET_VOCAB_LIMIT=0`) so no ASCII/code/Cyrillic tokens are masked (`-Fast64k`/`-Fast48k` remain opt-in), and supports instant `--slot-save-path` / `-RestoreSlot` prompt-cache restore on startup (`~284 ms` for 5,108 tokens).
- **Windows 2 MiB Large Pages + Async PLE Prefetch** (`GGML_WIN_EXP_LP_MIB=5000`, `GGML_WIN_PLE_PREFETCH=2`): Overlaps Shard-2 per-layer-embedding reads with Layer 0 and eliminates TLB misses on hot weights.

### Opt-In Near-Lossless / Fast Modes (`-Base` / `-ExFold` / `-Fast`)
- **BASE v2 Sensitivity-Calibrated Per-Layer `E[40]`+`D[40]` + Residency-Aware TG (`-Base` / `-Base -Fast`, `arXiv:2609.36222v1` + `arXiv:2610.22454`)**: Pre-calibrated PCA-128 ridge expert-energy predictor ([`lowend/calibration/qwen4_base_r128.bin`](calibration/qwen4_base_r128.bin), `40.04 MiB`, `avg R² = 0.7664`). Protects `L0..1` + `L6..19` core and `3.22×`-sensitive QSA layers while compressing the `27×–95×` less sensitive `L20..39` back half with Head32/Tail32/Control exact protection (`-Base` `V2_BAL_D`: **`-25%` lower KL** `0.0196`, `-18.5%` avgK, **`+12–15%` faster 14K sparse-QSA PP** `78.2 → 87.2–89.7 t/s`; `-Base -Fast` `V2_FAST`: **`3.2×` lower ΔPPL** `+3.08%` vs `+9.75%`, `-30%` KL, Balanced-level Top-1 `95.8%`, `3/3` Needles). On 16 GB laptops, adds pre-`ffn_shexp` early-load overlap + residency-aware TG (`P3_RES_ONLY`: `decay=1.0, missP=0.35, missF=0.05`, **`100%` Top-1** & `-16%` KL on `t=5` draft waves, 0-ULP no-op when resident). See [BASE.md](BASE.md).
- **ExFold Unified MoE Expert Folding (`-ExFold`, `arXiv:2608.24938`)**: Pre-calibrated directed scalar-projector table ([`lowend/calibration/qwen4_exfold.bin`](calibration/qwen4_exfold.bin), `10.0 MiB`, calibrated on 15,099 diverse tokens). Now enables `PP_PROTECT=16` by default (`3×` lower KL: `0.065`, `+0.79%` ΔPPL at `+11–18%` PP).
- **`-Fast` Mode**: Combines ExFold (`PP_PROTECT=16`) with lenient MTP acceptance (`GGML_SPEC_LENIENT_P=0.50`, `p_min=0.55`).

---

### Experimental approximations & research notes

- [RidgeFill calibration and local results](RIDGEFILL.md) cover an opt-in Qwen4Exp prefill projection path (disabled by default; v2 fixes needle recall but shows `~10%` Top-1 flip / `+3–5%` ΔPPL).
- [BASE & MoE exploration notes](BASE.md) include full KL/ΔPPL/TG/PP ablations for BASE-Lite, Fixed Full BASE, Adaptive BASE, plus archived negative/rejected notes for 2-branch MTP trees (`TreeWY`) and `SPTS`.

## Verified Benchmarks (Qwen4-35B-A3B `IQ3_XXS`)

### Desktop — Intel Core i7-9700KF (8C/8T Coffee Lake, 32 GB DDR4-2700, `-t 7 -tb 7`, `DIO=0`)
| Mode | Sampling | Cold (t/s) | Prose (t/s) | Code (t/s) | PP 2.8k (t/s) |
|---|---|---:|---:|---:|---:|
| Default (Lossless) | `temp=0.0` (greedy) | `23.9` | `22.3–25.5` | `25.2` | **`92.9–94.8`** |
| Default (Lossless) | `temp=1.0` (real chat) | `21.5` | **`23.5`** | **`22.7`** *(3-seed mean)* | **`94.2`** |
| `-ExFold` | `temp=0.0` | `23.3–27.4` | `21.8–25.3` | `24.5–24.8` | **`111.2`** |
| `-Fast` (ExFold + lenient) | `temp=1.0` (real chat) | `24.5` | `25.9` | **`26.1`** | **`108.8–111.0`** |

### Laptop — AMD Ryzen 7 5700U (8C/16T Zen 2, 16 GB DDR4-3200, NVMe, Expert-Pack, `DIO=1`)

#### Previous Pre-`e1563727` Baselines
| Config | Combined Prefill (t/s) | 128-tok Decode (t/s) | Peak Process Commit |
|---|---:|---:|---:|
| Pre-DIO baseline | `56.75` | `17.81` | `862.6 MiB` |
| Local v3 + HC Package 1 + DIO v3 | **`65.66–68.68`** | **`16.75–20.06`** | **`857.5 MiB`** |
| HC Package 1 isolated (DIO off) | **`66.73`** (`+18.9%`) | **`18.49`** (`+21.4%`) | `852.3 MiB` |

#### `5c19b264` (PP Pack 1+2 + `-Base`) Clang 23.1.8 (`llvm-mingw`) ThinLTO + PGO (`-t 8 -tb 8 -td 6 -c 4096`, non-elevated)
| Mode | `pp2k` Cold / Warm (t/s) | `pp_code` / `qa2k` (t/s) | **Combined 4× PP (9,166 tok)** | `tg128_code` / `tg512_r2r` / `tg256_chat` (post-PP) | **Comb. 896-tok TG** | Peak Commit | `QA` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Default Lossless (`DIO=1`, `ub=512`)** | `72.91` / **`94.89`** | `71.44` / `75.61` | **`77.89 t/s`** | `18.34` / `18.77` / `16.92 t/s` | **`18.14 t/s`** | `834.6 MiB` | Pass |
| Default Lossless (`DIO=0`, `-NoDio`) | `76.35` / `88.77` | `71.21` / `82.24` | `79.15 t/s` | `18.28` / `18.79` / `16.94 t/s` | `18.15 t/s` | `828.6 MiB` | Pass |
| **`-Base` (Full PCA-128, `E_PP=0.85`, `DIO=1`)** | `88.52` / **`100.52`** | `86.44` / `88.06` | **`90.72 t/s`** | `19.18` / `18.57` / `16.96 t/s` | `18.16 t/s` | `875.3 MiB` | Pass |
| **`-Base` + B1 (`E_PP=0.72`, `Head32/Tail32/Ctrl`, `L2..37`)** | **`94.12`** / **`103.84`** | **`95.26`** / **`97.26`** | **`97.53 t/s`** *(+25.2%)* | **`20.38`** / `19.19` / `17.94 t/s` | **`18.97 t/s`** | `876.1 MiB` | Pass |
| **`-Base -Fast` + B1 (`E_PP=0.50`, `D_PP=80`, `L1..38`, `Q7=1`)** | **`105.75`** / **`117.73`** | **`106.46`** / **`114.80`** | **`110.90 t/s`** *(+42.4%)* | `19.32` / **`20.25`** / **`18.45 t/s`** | **`19.57 t/s`** | `875.4 MiB` | Pass |
| **`-ExFold` (`P_PP=4`, `PP_PROTECT=16`, `DIO=1`)** | `82.51` / `94.56` | `80.80` / `89.68` | **`86.54 t/s`** | `21.34` / `21.00` / `18.77 t/s` | **`20.36 t/s`** | **`675.5 MiB`** | Pass |
| **`-Fast` (`P_PP=3`, `PP_PROTECT=16`, `DIO=1`)** | `90.69` / **`103.75`** | `85.54` / `90.24` | **`92.27 t/s`** | **`21.60`** / **`22.16`** / **`21.71 t/s`** | **`21.95 t/s`** | **`678.5 MiB`** | Pass |

#### `7f8cf878` Long-Context Sparse QSA Scaling (`-c 32768`, Full 248K Vocab, `EARLY_LOAD=3`, AC Power, `11.1 GiB` Free RAM)
| Context Range | Tokens Evaluated | **PP Speed** | Wall Time | **TG Speed** (`acc`) | Working Set |
|---|---:|---:|---:|---:|---:|
| **`0 → 2.1K`** (dense FA) | 2,105t | **74.86 t/s** | 28.1s | **19.51 t/s** (30t) | 10,621 MiB |
| **`0 → 8.2K`** | 8,195t | **82.34 t/s** | 99.5s | — | 10,440 MiB |
| **`8.2K → 16.4K`** (pure sparse QSA) | 8,303t | **82.96 t/s** | 100.1s | **14.38 t/s** (128t, 64.8%) | 10,832 MiB |
| **`0 → 24.9K`** (full 25K cold PP) | 24,912t | **77.14 t/s** | 323.0s | **12.09 t/s** (128t, 66.7%) | 11,377 MiB |

- **30.7K `GGML_PROFILE_OPS` A/B (`f522a93e` → `7f8cf878`):** `15.3K → 30.7K` PP jumped **`37.03 → 43.91 t/s` (`+18.6%`**, even on battery vs AC baseline!) and `30.7K` TG jumped **`6.89 → 8.80 t/s` (`+27.7%`)**; total 10-layer QSA cost fell **`2.30×`** in PP (`3,379 → 1,469 ms`/ubatch) and **`2.76×`** in TG (`42.1 → 15.3 ms`/step). Verified 100% lossless (`2K QA` bit-exact `sha=2DEB54067C0E`, `10.8K` 3-needle sparse QSA retrieval `3/3 PASS`).

#### `8ad79a73` Post-Reboot (`GGML_MOE_EARLY_LOAD=3` + Windows `Disable-MMAgent -MemoryCompression`, `-t 8 -tb 8 -td 6 -c 4096`)
| Mode | `pp2k` Cold / Warm (t/s) | `pp_code` / `qa2k` (t/s) | **Combined 4× PP (9,166 tok)** | `tg128_code` / `tg512_r2r` / `tg256_chat` (post-PP) | **Comb. 896-tok TG** | Peak Commit | `QA` / SHA |
|---|---:|---:|---:|---:|---:|---:|---|
| Default Lossless (`EARLY_LOAD=0`) | `81.95` / `91.76` | `76.25` / `86.93` | `83.87 t/s` | `21.32` / `17.83` / `17.23 t/s` | `18.08 t/s` | `839.7 MiB` | Pass / Exact |
| **Default Lossless (`EARLY_LOAD=3`)** | `75.77` / `89.46` | **`84.99`** / **`87.63`** | **`83.99 t/s`** *(+7.8% vs `5c19`)* | `20.06` / **`19.68`** / **`18.09 t/s`** | **`19.25 t/s`** *(+6.5%)* | `840.6 MiB` | **Pass / 0-ULP** |
| `-Base` + B1 (`EARLY_LOAD=0`) | **`96.09`** / **`105.39`** | **`95.57`** / `94.73` | **`97.90 t/s`** | **`22.92`** / **`19.41`** / `15.52 t/s` | `18.49 t/s` | `880.3 MiB` | Pass / Exact |
| **`-Base` + B1 (`EARLY_LOAD=3`)** | `95.45` / `103.22` | `89.87` / `93.80` | **`95.49 t/s`** | `22.42` / `19.21` / **`18.62 t/s`** | **`19.43 t/s`** *(+5.1%)* | `881.3 MiB` | **Pass / 0-ULP** |

- **16 GB Tight-RAM / 32k-Ctx Stress (`EARLY_LOAD=3` vs `0`):** Under heavy RAM pressure (`Memory Compression` active pre-reboot), `EARLY_LOAD=3` boosted comb. TG **`+50.2%`** on Default Lossless (`10.73 → 16.12 t/s`) and **`+39.9%`** on `-Base` (`12.12 → 16.95 t/s`, `tg128_code` `9.07 → 19.05 t/s`). On cold `Ctx=32768` (`laptop_bench.py`, charger), `mode=3` hit **`14.14 t/s`** (`+45.9%` vs `mode=0` `9.69 t/s`, `+15.0%` vs `mode=2` `12.30 t/s`, with zero PP regression `44.08` vs `44.80 t/s`).
- **Windows 16 GB NVMe Tip:** Running `Disable-MMAgent -MemoryCompression` (in Admin PowerShell + reboot) eliminates 2–3 core `Memory Compression` CPU spikes under tight RAM and raised Default Lossless PP from `77.89 → 83.99 t/s` (`+7.8%`).

- **Zen 2 `GGML_IQK_Y_CHUNK=32` (`lowend/run_laptop.ps1`):** Verified via 25-graph `GGML_PROFILE_OPS=1` (`-7.0%` on `MUL_MAT[q5_k_r4]`, `-6.6%` on `MUL_MAT[q4_k_r4]`, `-56 ms/graph`, 0-ULP bit-exact, 0 extra RAM; isolated sweep `79.03 → 85.13 t/s` combined PP). `GGML_DN_WY_SPLIT=1` (auto) is kept on `-t 8` since forcing `=2` regressed `DELTA_NET` by `+10.5%` when `32 % 8 == 0`.

#### `e1563727` Clang 23.1.8 (`llvm-mingw`) ThinLTO + PGO (`-t 8 -tb 8 -td 6 -c 4096`, non-elevated user session)
| Mode | `pp2k` Cold / Warm (t/s) | `pp_code` / `qa2k` (t/s) | **Combined 4× PP (9,165 tok)** | `tg128_code` / `tg512_r2r` / `tg256_chat` (post-PP) | Peak Commit | `QA` Needle |
|---|---:|---:|---:|---:|---:|---|
| **Default Lossless (`DIO=1`, `ub=512`)** | `75.89` / `82.32` | `71.71` / `78.36` | **`76.92 t/s`** | `16.23` / `15.31` / `17.26 t/s` | `832.4 MiB` | Pass |
| Default Lossless (`DIO=0`, `-NoDio`) | `72.14` / `86.52` | `53.72` / `59.37` | `66.19 t/s` | `11.49` / `17.16` / `14.28 t/s` | `827.2 MiB` | Pass |
| **`-ExFold` (`P_PP=4`, `DIO=1`, `ub=128`)** | `88.15` / `96.62` | `78.55` / `100.44` | **`90.05 t/s`** | `20.46` / `19.48` / `17.78 t/s` | **`673.7 MiB`** | Pass |
| **`-Fast` (`P_PP=3` + lenient, `DIO=1`)** | `97.95` / **`103.42`** | `97.92` / `99.71` | **`99.73 t/s`** | `19.55` / **`21.30`** / **`20.05 t/s`** | **`673.8 MiB`** | Pass |

#### Head-to-Head Laptop TG A/B (Fresh Thermal State, 896 Total Tokens, 100% Bit-Exact SHA-256)
| Mode & Build | `tg128_code` (greedy) | `tg512_r2r` (greedy) | `tg256_chat` (`temp=1.0`) | **Combined 896-tok TG** | Commit |
|---|---:|---:|---:|---:|---:|
| Default Lossless — `m23pgo` (prev PGO baseline) | `18.27` | **`16.14`** | `13.64` | **`15.59 t/s`** | `808.3 MiB` |
| Default Lossless — `v3_alloc` (prev pre-`e1563727`, non-PGO) | `18.53` | `14.75` | `12.35` | `14.37 t/s` | `787.4 MiB` |
| **Default Lossless — `e1563727` ThinLTO + PGO** | **`19.14`** (`+4.8%`) | `15.08` | **`15.11`** (`+10.8%`) | **`15.56 t/s`** (`+8.3%` vs `v3_alloc`) | **`785.8 MiB`** |
| `-Fast` — `m23pgo` (prev PGO baseline) | `20.78` | `21.43` | `19.54` | `20.76 t/s` | `663.1 MiB` |
| **`-Fast` — `e1563727` ThinLTO + PGO** | **`22.27`** (`+7.2%`) | **`21.85`** (`+2.0%`) | **`20.22`** (`+3.5%`) | **`21.41 t/s`** (**`+3.1%`**) | **`659.4 MiB`** |

---

## Quickstart (Windows)

### 1. Build (3-Stage Clang ThinLTO + PGO)
Requires LLVM/Clang 23 (`clang-cl`, `lld-link`, `llvm-profdata`), Ninja, CMake, and Visual Studio Build Tools:

```powershell
# Desktop (Intel Coffee Lake / Skylake)
.\lowend\build_pgo.ps1 -Arch skylake -ModelPath "C:\path\to\Qwen4-35B-A3B-00001-of-00002.gguf" -Vulkan

# Laptop (AMD Ryzen 5700U / Zen 2)
.\lowend\build_pgo.ps1 -Arch znver2 -ModelPath "D:\path\to\Qwen4-35B-A3B-00001-of-00002.gguf"
```

Or quick non-PGO Release build (MinGW Clang or `clang-cl`):
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
  -DCMAKE_EXE_LINKER_FLAGS="advapi32.lib psapi.lib" `
  -DGGML_OPENMP=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_AVX512=OFF `
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build --target llama-server -j 8
```

### 2. Optional Offline GGUF Packing (Recommended for 16 GB Laptops)
```powershell
# Contiguous [up|gate|down] Expert-Pack (100% 0-ULP bit-exact, -11.5 GiB Private RAM)
python .\lowend\build_optimized_gguf.py --expert-pack `
  --input "path\to\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  --output "path\to\qwen4_epack\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-REPACKED-00001-of-00002.gguf"
```

### 3. Run Server
```powershell
# Desktop (32 GB RAM)
.\lowend\run_desktop.ps1 -ModelPath "C:\path\to\model.gguf"             # Default lossless
.\lowend\run_desktop.ps1 -ModelPath "C:\path\to\model.gguf" -ExFold     # ExFold (+18-33% PP)
.\lowend\run_desktop.ps1 -ModelPath "C:\path\to\model.gguf" -Fast       # ExFold + lenient MTP
.\lowend\run_desktop.ps1 -ModelPath "C:\path\to\model.gguf" -FullVocab  # Full 248k multilingual vocab
.\lowend\run_desktop.ps1 -Help

# Laptop (16 GB RAM, NVMe DIO v3)
.\lowend\run_laptop.ps1 -ModelPath "D:\path\to\epack-model.gguf"
.\lowend\run_laptop.ps1 -ModelPath "D:\path\to\epack-model.gguf" -ExFold
.\lowend\run_laptop.ps1 -ModelPath "D:\path\to\epack-model.gguf" -Fast
.\lowend\run_laptop.ps1 -Help
```
