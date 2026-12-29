# Experimental RidgeFill for Qwen4Exp

RidgeFill trades prompt fidelity for speed. Leave it off for work that depends on
exact recall. A projection is used only for target microbatches with no requested
logits and at least `GGML_RIDGEFILL_MIN_UB` tokens (default 64). The remaining
microbatches run the normal graph and read the approximate state. A CLI batch
with only one microbatch generally has no eligible prefix.

With split 16, blocks 0 through 15 run in full. Block 16 supplies its actual
post-mixer input and updates its cache. Blocks 17 through 39 use predicted
inputs. The upper blocks skip the feed-forward networks and attention outputs,
but still write KV, indexer and recurrent state. PLE history and MTP hidden rows
also use approximations. DFlash capture and graph split mode bypass this path.

## Local trial

Run in a fresh PowerShell session from the repo root. Point the paths at a
patched CLI, the first GGUF shard, a representative calibration text and a
separate evaluation prompt. Use a new output filename for each calibration.

```powershell
$cli = '.\build_ridgefill\bin\llama-cli.exe'
$model = (Get-ChildItem 'D:\Downloads\Edge\qwen4_epack\*00001-of*.gguf').FullName
$map = "$PWD\build_ridgefill\trial.bin"
$cal = '.\build_ridgefill\cal_input.txt'
$test = '.\build_ridgefill\qa.txt'
$env:GGML_MTP_VOCAB_LIMIT = '32768'
$env:GGML_TARGET_VOCAB_LIMIT = '65536'
$env:GGML_PP_MOE_DIO = '1'
$opts = @('-m', $model, '-ngl', '0', '-t', '8', '-tb', '8', '-c', '4096',
          '-b', '512', '-ub', '128', '-rtr', '-mqkv', '-dple', '-fa', 'on',
          '-ctk', 'q8_KV', '-ctv', 'q8_0', '-ictk', 'q8_0', '-wgt', '8', '-amb', '128',
          '--spec-type', 'mtp:n_max=5,p_min=0.70', '--spec-ckpt-mode', 'per-step',
          '-mtprot', 'iq3_k_r4', '-td', '6', '-tbd', '8', '--no-warmup',
          '--no-display-prompt', '--simple-io', '--temp', '0')

if (Test-Path -LiteralPath $map) { throw 'Choose a new map filename.' }
$env:GGML_RIDGEFILL_SPLIT = '16'
$env:GGML_RIDGEFILL_CAL_OUT = $map
$env:GGML_RIDGEFILL_CAL = '1'
try { & $cli @opts -f $cal -n 1 } finally { $env:GGML_RIDGEFILL_CAL = '0' }
if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $map)) { throw 'Calibration failed.' }

$env:GGML_RIDGEFILL_PATH = $null
& $cli @opts -f $test -n 12
$env:GGML_RIDGEFILL_PATH = $map
try { & $cli @opts -f $test -n 12 } finally { $env:GGML_RIDGEFILL_PATH = $null }
```

The fit runs at normal CLI exit and uses `GGML_RIDGEFILL_LAMBDA=0.03` by
default. Wait for `[ridgefill-cal] saved`. On the next run check for
`[ridgefill] executing prefix projection`. Loading the file alone does not
confirm execution. RFIL v1 records dimensions and split, with no model
fingerprint. Use the same weights for calibration and inference. Start a fresh
process and avoid reusing prompt checkpoints when changing modes or maps.

## Measurements

Ryzen 7 5700U, 16 GB, NVMe, Qwen4-35B-A3B expert pack, CPU only, eight workers,
MTP on, laptop kernel settings, ExFold off. A 3,250-token sample of repository
text and code produced a 96.4 MiB map file. This is a smoke test of one fit.

The 1,361-token evaluation prompt placed the number `42719` before a C++
excerpt and asked for the number at the end. CLI runs used fresh processes
in on/off/off/on order, with no OS cache flush. The baseline includes the
same CLI optimization that requests only the last logit row per Qwen4 MTP
prompt batch. Throughput is total prompt tokens divided by total prompt time.

| CLI mode | Individual PP (tokens/s) | Combined PP | Correct recall |
|---|---|---:|---:|
| Off | 55.11, 61.53 | 58.14 | 2/2 |
| Split 16 | 87.40, 82.15 | 84.69 | 0/2 |

This fit increased CLI throughput by 45.7% and reduced prompt time by 31.3%.
The two trials repeated one question. They establish a concrete failure case
and do not estimate general accuracy.

The local server used `-b 512 -ub 512`, one slot, temperature zero,
12 generated tokens and `cache_prompt=false`. Each mode ran both prompts on
one fresh server, with the baseline server first. The second prompt changed
the number and the label to a conference room code. Both requests evaluated
all 1,361 prompt tokens. The table scores the initial digits of the response.

| Server mode | Project number (42719) | Room code (80536) | Combined PP (tokens/s) |
|---|---|---|---:|
| Off | 42719 | 80536 | 59.27 |
| Split 16 | 424242 | 019283 | 69.94 |

Server throughput increased 18.0%. The CLI and server timings include variable
NVMe reads and different batch scheduling. Neither result demonstrates a
reliable 50% gain. The non-MTP CLI also repeated `42` on the first prompt,
so the failure persisted without speculative decoding.

## Follow-up fit with 32,768 tokens

The [experimental calibration file](calibration/qwen4_ridgefill_32768.bin) contains 24 RFIL v1 maps
(101,056,632 bytes), with the original split of 16 and lambda of 0.03.
The old `rf16.bin` remains local. To try the bundled fit with a patched
binary, set `GGML_RIDGEFILL_PATH` to the absolute path of
`lowend/calibration/qwen4_ridgefill_32768.bin` with calibration disabled.

Each of eight windows contributed the first 4,096 model tokens from its own
source. The calibration runner cleared model state between windows and kept
the running regression statistics. It used 512-token CPU microbatches without
MTP and parallelized independent rows of the cross-products. The first fit
used a single 3,250-token prompt, 128-token microbatches and MTP. The comparison
therefore measures the two resulting files, with several changes to the fit.

| Window | Material |
|---|---|
| 1 | Shuffled general-knowledge questions and answers from the Jeopardy example |
| 2 | Factual extraction, assistant prompts and technical documentation |
| 3 | Generated arithmetic, probability, geometry and algebra exercises |
| 4 | C++ examples and sampling tests |
| 5 | TypeScript and Python from the web UI, benchmark and schema tools |
| 6 | Repository discussion excerpts |
| 7 | Kanji mnemonics and generated multilingual word problems |
| 8 | Server test scenarios, synthetic records, JSON, CSV and SQL |

For a direct check, a separate full-model run captured the first 1,024
tokens of the held-out C++ recall prompt. The comparison applied each stored
int8 map to the same block-16 input and compared its prediction with the
full model's post-mixer input at that block. Block 16 itself uses the actual
input at runtime, leaving 23 predicted blocks. Relative L2 is the norm of
all prediction errors divided by the norm of all reference activations.
Cosine similarity is averaged over token and block pairs.

| Predicted blocks | Relative L2, 3,250 | Relative L2, 32,768 | Cosine, 3,250 | Cosine, 32,768 |
|---|---:|---:|---:|---:|
| 17–23 | 0.921 | 0.731 | 0.583 | 0.697 |
| 24–31 | 1.042 | 0.820 | 0.466 | 0.587 |
| 32–39 | 1.079 | 0.850 | 0.437 | 0.550 |
| All | 1.033 | 0.814 | 0.492 | 0.608 |

All 23 blocks improved on this prefix. Overall relative L2 fell 21.2%.
The larger fit still missed both server answers and returned `42717` on
the CLI when asked for `42719`. Keep it disabled for normal use.

The table pools two server runs per mode, each with the same two 1,361-token
prompts. Run 1 includes the earlier baseline and small-map measurements. Run 2
used fresh servers back to back in the order small map, off, large map. Total
tokens divided by total prompt time gives pooled throughput. The first digits
of each answer were identical across the two runs of each mode.

| Calibration | Run 1 PP | Run 2 PP | Pooled PP (tokens/s) | Project | Room |
|---|---:|---:|---:|---|---|
| Off | 59.27 | 64.58 | 61.81 | 42719 | 80536 |
| 3,250 tokens | 69.94 | 76.16 | 72.92 | 424242 | 019283 |
| 32,768 tokens | 92.41 | 71.16 | 80.41 | 42715 | 584027 |

The large map measured 30.1% above the pooled baseline. In the back-to-back
run the gain was 10.2%. Both maps perform the same projection work. Cache and
I/O conditions varied, so these measurements do not establish a speed benefit
from using more calibration data.

Local artifacts under `build_ridgefill/cal32/` include `fit.log`, `projection.csv`,
`server_results.csv` and the PowerShell runners. The SHA-256 of the large map is
`0234348ad2f9c7e53eb547d97e16129dcf0df2b0d14f9c23d435d981e1c30cc6`.

---

## RidgeFill v2: 4-Stream Hyper-Connections, Split 20/40, Block-32 `Q8_0_R8`, and Exact Tail

Auditing the paper (arXiv:2611.09709, §2.2 & §5 *Qwen3.8-Flash-Next*) identified why RFIL v1 failed exact needle recall:
1. **Collapsed 1-stream input (`2048`) vs. 4-stream `res_hc` (`8192`):** Qwen4Exp uses 4 parallel Gated Residual streams (`hc = 4`). Tapping `cur` *after* layer 16's `hc_attn_mix` discarded 75% of the residual state. RFIL v2 captures all 4 streams entering split layer $S$ (`d_in = 8192 -> d_out = 2048`).
2. **Split depth `16/40` (40%) vs. `20/40` (50%):** Matching Flash-Next's 50% split (`24/48`) keeps 5 of 10 QSA sparse-attention layers exact.
3. **Block-32 `Q8_0` → native `Q8_0_R8` (`iqk_mul_mat`):** Replaces per-row int8 scales and FP32 dot loops with portable block-32 `Q8_0` on disk (`323.1 MiB` for 19 maps at split 20), repacked to `Q8_0_R8` on load and executed via AVX2 integer `iqk_mul_mat` (quantizing `h_S` once per ubatch across all 19 late layers).
4. **Configurable exact tail & prompt bounds:** Added `GGML_RIDGEFILL_TAIL` (default `2048`), `GGML_RIDGEFILL_HEAD` (default `0`), `GGML_RIDGEFILL_MIN_PROMPT`, and clean batch-boundary splits in `server-context.cpp` and `main.cpp`, plus `GGML_RIDGEFILL_EVAL_PATH` for exact held-out L2/cosine auditing and multi-threaded AVX2 calibration (`GGML_RIDGEFILL_CAL_STRIDE`).

Legacy RFIL v1 files remain loadable. Because a v2 `8192 -> 2048` projector is `323.1 MiB` (above GitHub's 100 MiB file limit), calibrate locally with `GGML_RIDGEFILL_CAL=1 GGML_RIDGEFILL_SPLIT=20` rather than committing the `.bin`.

### Desktop measurements (i7-9700KF 70W TDP, 32 GB DDR4-2800, `-t 7 -tb 7 -b 512 -ub 512`, `High`, `temp=0`)

Calibrated on 42,073 tokens across 12 diverse windows (raw + ChatML C++, Python, docs, TypeScript, math, JSON/SQL, prose, QA; strictly excluding evaluation files).

**Held-out projection accuracy** (1,644 tokens of `src/graphs/build_qwen4exp.cpp`):
- RFIL v1 (`1-stream 2048`, `S=16`): `rel_L2 = 0.8163`, `cos = 0.6034` (QSA layer 35: `cos = 0.5105`)
- RFIL v2 (`4-stream 8192`, `S=20`, `Q8_0`): **`rel_L2 = 0.7476`**, **`cos = 0.6928`** (QSA layer 35: **`cos = 0.6805`**, `+0.170`)

**Filled-region 7.1K needle recall & PP speed** (5-digit needles `42719` & `80536` planted deep in the filled prefix):

| Mode | 1.5K PP (`1,499` tok) | 7.1K PP (`7,142` tok) | vs Exact | N1 (`42719`) | N2 (`80536`) |
|---|---:|---:|---:|---|---|
| `Exact` (`-ub 512`) | `85.66` *(cold)* | `82.02 t/s` | `1.00×` | `42719` | `80536` |
| `RFv1_T2048` (1-stream `S16`) | `94.60` *(bypass)* | `105.22 t/s` | `1.28×` | `248305` (fail) | `541925` (fail) |
| `RFv2_T2048` (4-stream `S20`) | `94.74` *(bypass)* | `103.47 t/s` | `1.26×` | **`42719`** | **`80536`** |
| `RFv2_T1024` (4-stream `S20`) | `103.23 t/s` | `109.77 t/s` | `1.34×` | **`42719`** | **`80536`** |
| `RFv2_T256` (4-stream `S20`) | `121.66 t/s` | `115.37 t/s` | `1.41×` | **`42719`** | **`80536`** |
| `ExFold` (`P_PP=4`, no RF) | `108.88 t/s` | `93.50 t/s` | `1.14×` | `42719` | `80536` |

On a 13.5K 4-needle + 5K 4-hop variable-tracing + 5K injected-bug code comprehension stress test, pure `RFv2_T2048` (`105.0 t/s`, `+34%`) and `RFv2_T512` (`110.2 t/s`, `+41%`) passed every task (including verbatim code/comment recall), whereas double-stacking `ExFold (P_PP=4)` + `RFv2` (`117.6–119.5 t/s`, `+50–53%`) broke the 4-hop chain and introduced minor identifier drift. Do not stack `ExFold P_PP=4` on top of RidgeFill.

### Full-248K-Vocab KL / ΔPPL / Top-1 Comparison (RidgeFill v2 vs. ExFold)

Measured on 128 teacher-forced continuation positions (2 held-out 4,536-token docs: `build_qwen4exp.cpp` + `PP_RESEARCH.md`, MTP off, full 248K vocab):

| Mode | 4.5K PP | vs Exact | Top-1 Agreement | Median KL | Mean KL | p95 KL | ΔNLL | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Exact` | `82.96 t/s` | `1.00×` | `100.0%` (`128/128`) | `0.0000` | `0.0000` | `0.0000` | `+0.0000` | `+0.00%` |
| `ExFold_PP6` (`P_PP=6`, exact TG) | `89.46 t/s` | `1.08×` | `93.8%` (`120/128`) | `0.0169` | `0.1170` | `0.5492` | `+0.0216` | `+2.18%` |
| `ExFold_PP4` (`P_PP=4`, exact TG) | `94.88 t/s` | `1.14×` | `89.1%` (`114/128`) | `0.0318` | `0.2114` | `1.0178` | `+0.1343` | `+14.37%` |
| `ExFold_PP4_TG6` (`P_PP=4, P_TG=6, T0=0`) | `93.93 t/s` | `1.13×` | `87.5%` (`112/128`) | `0.0397` | `0.2450` | `1.0095` | `+0.1527` | `+16.49%` |
| `RFv2_T2048` (4-stream `S20`) | `101.53 t/s` | `1.25×` | `89.8%` (`115/128`) | `0.0303` | `0.1747` | `0.7210` | `+0.0508` | `+5.21%` |
| `RFv2_T1024` (4-stream `S20`) | `114.33 t/s` | `1.40×` | `90.6%` (`116/128`) | `0.0427` | `0.2131` | `0.9144` | `+0.0421` | `+4.30%` |
| `RFv2_T512` (4-stream `S20`) | `123.89 t/s` | `1.49×` | `89.1%` (`114/128`) | `0.0538` | `0.2302` | `1.1829` | `+0.0306` | `+3.11%` |
| `RFv2_T256` (4-stream `S20`) | `127.87 t/s` | `1.54×` | `85.2%` (`109/128`) | `0.0626` | `0.2609` | `1.2083` | `+0.0355` | `+3.61%` |

**Honest takeaway:** Even with v2 fixing needle recall and outperforming `ExFold_PP4` on both PP speed (`114–124` vs `94.9 t/s`) and perplexity (`+3.1–4.3%` vs `+14.4%` ΔPPL), **`~90%` Top-1 agreement is still a real lossy tradeoff** (not near-lossless), costing `+323 MiB` RAM. Keep RidgeFill strictly opt-in and OFF by default.
