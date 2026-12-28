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
- **SSD-LLaMA Contiguous Expert-Pack (`lowend/build_optimized_gguf.py --expert-pack`)**: Offline packs each `(layer, expert)` `[up | gate | down]` triplet contiguously on 4 KiB boundaries (zero-copy strided load, `-11.5 GiB` Private RAM, 1 sequential NVMe read instead of 3 scattered faults).
- **Windows Direct I/O v3 (`GGML_PP_MOE_DIO=1`)**: Overlapped async ring buffer for streaming cold experts directly off NVMe on 16 GB laptops without thrashing the OS file cache (disabled on 32 GB desktops).
- **Windows 2 MiB Large Pages + Async PLE Prefetch** (`GGML_WIN_EXP_LP_MIB=5000`, `GGML_WIN_PLE_PREFETCH=2`): Overlaps Shard-2 per-layer-embedding reads with Layer 0 and eliminates TLB misses on hot weights.

### Opt-In Near-Lossless / Fast Modes (`-ExFold` / `-Fast`)
- **ExFold Unified MoE Expert Folding (`arXiv:2608.24938`)**: Pre-calibrated directed scalar-projector table ([`lowend/calibration/qwen4_exfold.bin`](calibration/qwen4_exfold.bin), `10.0 MiB`, calibrated on 15,099 diverse tokens covering C++/Python/Rust/SQL code, math, English prose, and Ukrainian/Cyrillic). Replaces destructive `-ser` expert skipping with directional folding (`P_PP=4, P_TG=6, D_TG=18`, `loss <= 0.99` safeguard).
- **`-Fast` Mode**: Combines ExFold with lenient MTP acceptance (`GGML_SPEC_LENIENT_P=0.50`, `p_min=0.55`).

---

## Verified Benchmarks (Qwen4-35B-A3B `IQ3_XXS`)

### Desktop — Intel Core i7-9700KF (8C/8T Coffee Lake, 32 GB DDR4-2700, `-t 7 -tb 7`, `DIO=0`)
| Mode | Sampling | Cold (t/s) | Prose (t/s) | Code (t/s) | PP 2.8k (t/s) |
|---|---|---:|---:|---:|---:|
| Default (Lossless) | `temp=0.0` (greedy) | `23.9` | `22.3–25.5` | `25.2` | **`92.9–94.8`** |
| Default (Lossless) | `temp=1.0` (real chat) | `21.5` | **`23.5`** | **`22.7`** *(3-seed mean)* | **`94.2`** |
| `-ExFold` | `temp=0.0` | `23.3–27.4` | `21.8–25.3` | `24.5–24.8` | **`111.2`** |
| `-Fast` (ExFold + lenient) | `temp=1.0` (real chat) | `24.5` | `25.9` | **`26.1`** | **`108.8–111.0`** |

### Laptop — AMD Ryzen 7 5700U (8C/16T Zen 2, 16 GB DDR4-3200, NVMe, Expert-Pack, `DIO=1`)
| Config | Combined Prefill (t/s) | 128-tok Decode (t/s) | Peak Process Commit |
|---|---:|---:|---:|
| Pre-DIO baseline | `56.75` | `17.81` | `862.6 MiB` |
| Local v3 + HC Package 1 + DIO v3 | **`65.66–68.68`** | **`16.75–20.06`** | **`857.5 MiB`** |
| HC Package 1 isolated (DIO off) | **`66.73`** (`+18.9%`) | **`18.49`** (`+21.4%`) | `852.3 MiB` |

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
