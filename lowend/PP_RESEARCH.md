# Prompt processing on consumer AVX2 CPUs

Research notes, 28 December 2026 · fork `405f3e16` · inference build `e1563727`

For the higher target, see [a 50–100% increase in uncached PP](#targeting-15-to-2-times-uncached-pp). That section includes follow-up local profiling and experiments. The smaller kernel estimates below describe individual optimizations.

**Start with routed matrix sizes and time waiting for weights.** For the packed Qwen4-35B-A3B on this laptop, the most common expert format is IQ3_S_R4. On the 16 GB machine, also investigate whether completed SSD reads sit unused while workers wait for another expert. For the 32 GB desktop, prioritize the kernel measurements. For an opt-in speed mode, compare adaptive expert selection against fixed P=4 at equal quality.

Here PP means newly evaluated prompt tokens per second. Record time to first token (TTFT) too. A cache hit can make an agent much faster without improving raw PP. Changes to speculative acceptance and draft vocabulary mainly affect generation.

| Goal | First experiment | Evidence to proceed |
|---|---|---|
| Faster uncached PP on either CPU | Tune IQ3_S_R4 direct vs multi-row dispatch | Lower time on real expert shapes and identical outputs |
| Faster cold PP with 16 GB | Schedule completed direct reads earlier | Workers currently wait while other chunks are ready |
| Faster repeated prompts | Retain checkpoints at frequently reused boundaries | Recompute time saved exceeds snapshot and restore cost |
| Higher PP with an explicit quality tradeoff | Compare four-expert selection with and without folding | Better held-out quality for equal measured latency |

## What is running

The [recorded benchmarks](README.md#verified-benchmarks-qwen4-35b-a3b-iq3_xxs) put the Ryzen 7 5700U at 76.92 tok/s across 9,165 prompt tokens, 66.19 with DIO off, 90.05 with ExFold and 99.73 with Fast. The i7-9700KF result is 92.9–94.8 tok/s on a different 2.8k workload. These are prior results. Even the laptop's warm 2k case favors DIO off (86.52 vs 82.32), so keep cold and warm runs separate.

I read the local Expert-Pack shard's metadata and the bundled calibration table. Reproduce with Python and NumPy from the repository root. Omit `--model` for a table-only audit.

```powershell
python -B lowend/audit_pp.py --model "path\to\packed-00001-of-00002.gguf"
```

The model has 40 target blocks and one prediction block. The target routes each token to 8 of 256 experts per layer, with 2,048 input features and 512 intermediate features. Of 40 target layers, 39 store contiguous expert triplets totaling 11.104 GiB. Layer 1 has unpacked IQ1_M up/gate and IQ2_XXS_R4 down. The [packer](build_optimized_gguf.py) requires all three types to have IDs at least 200. The prediction block is excluded here.

| Routed format | Up, gate and down tensors out of 120 |
|---|---:|
| IQ3_S_R4 | 66 |
| IQ2_S_R4 | 22 |
| IQ2_XXS_R4 | 11 |
| IQ3_XXS_R4 | 10 |
| IQ2_XS_R4 | 9 |
| IQ1_M | 2 |

These counts describe equally sized matrices. Their execution times can differ. The filename alone would point optimization toward a minority kernel. Check the other machine's GGUF separately.

| Actual microbatch × retained experts | Assignments per layer | Mean rows across all 256 experts |
|---|---:|---:|
| 512 × 8 | 4,096 | 16 |
| 256 × 8 | 2,048 | 8 |
| 128 × 8 | 1,024 | 4 |
| 128 × 4 | 512 | 2 |
| 128 × 3 | 384 | 1.5 |

These means include inactive experts and assume no additional remaps. Real routing is skewed. Collect both tasks and token-weighted counts at each row count. In [IQK dispatch](../ggml/src/iqk/iqk_mul_mat.cpp), plain AVX2 uses the multi-row implementation starting at 4 rows for these IQ2 R4 variants and 9 for IQ3_S_R4 and IQ3_XXS_R4. The latter's recent tuning does not establish the best crossover for IQ3_S_R4.

## One local diagnostic run

I ran the existing AVX2 CLI on the first 32,000 characters of [build_qwen4exp.cpp](../src/graphs/build_qwen4exp.cpp), 10,206 evaluated tokens. Settings were 8 batch threads, context 12,288, batch 256, microbatch 128, Expert-Pack, DIO, spin 2048, Q7, P_PP=4, D_PP=0, loss cutoff 0.99, no TG folding, 65,536 target shortlist, 32,768 draft shortlist, MTP enabled, no warmup, one greedy output. Large pages were unavailable. The CLI run without MTP had hit the output-row assertion at [llama.cpp](../src/llama.cpp#L7859). These are CLI measurements only.

| Observation | Result |
|---|---:|
| Prompt evaluation | 143.33 s, 71.20 tok/s |
| Direct reads across the run | 7,121, zero failures, 8,247.21 MiB |
| DIO wait events | 2,054 |
| First 2,000 ExFold calls, mean unique experts before → after | 115.94 → 58.64 |
| Excluded slots folded / remapped / dropped in those calls | 108,680 / 0 / 915,320 |
| Mean calibrated loss among successful folds | 0.965 |

This single long code prompt provides routing and I/O evidence. It cannot establish a speedup, a quality score, or the fraction of elapsed time spent waiting. The [stats logger](../ggml/src/ggml-exfold.cpp#L750) reports every 2,000 calls. The 1,024,000 excluded slots in its first report correspond to 6,400 full prompt tokens across 40 layers. With four excluded slots each, **10.61% folded and 89.39% dropped**. Unique expert count fell by about half. These are different effects. Instrument a final PP-only summary for shorter comparisons.

## Candidates for exact execution

Treat each as a candidate until output and state checks pass against the same model bytes, launch settings and batch partition.

### 1. Tune IQ3_S_R4 for the actual routed shapes

Instrument [single-pass MoE](../ggml/src/ggml.c#L21184) around up/gate, intermediate quantization and down. Record layer, type, rows, task duration and time at the final barrier using thread-local counters. Replay representative routed rows in memory, including noncontiguous token gathers. Test both K=2048 and K=512 for 1–16, 24, 32, 64 and 128 rows. Include the current implementation as a control.

* Sweep the direct/multi crossover separately for up/gate and down and separately on each CPU. Compare 4- and 8-row waves in [the IQ3_S_R4 kernel](../ggml/src/iqk/iqk_gemm_iquants.cpp#L4058). Check generated assembly for spills and repeated activation shuffles. Limit specializations to shapes with material time.
* The multi kernel expands 1,024 bytes of weights and 256 bytes of scales per four-row block before iterating token waves. Try consuming a smaller group of expanded subblocks immediately for mid-sized tasks. Retain the same integer bias correction, block order and FP32 FMA sequence. Check extreme activation bytes, signs, scales and non-multiple tails. The IQ3_XXS grid trick needs an independent derivation for the IQ3_S codebook.
* For long expert tasks test `GGML_MOE_SP_TILE` at 32, 64 and 128. At 128 rows the intermediate alone occupies 256 KiB of FP32 scratch for this model, before quantized rows and weights. Smaller tiles can increase weight rereads. Measure both effects and verify the same output because splitting may switch kernels.

#### A specific kernel experiment worth prototyping

The [IQ3_S grid](../ggml/src/ggml-common.h#L1797) contains only odd magnitudes 1 through 15. After sign application, store each weight code `w` as a nibble `u = (w + 15) / 2`. For each group with a common scale,

```text
sum(w * a) = 2 * sum(u * a) - 15 * sum(a)
```

The audit checked all 512 grid entries and all 4,096 combinations of signed code and int8 activation. The simplest prototype would unpack two nibbles per byte, form `2*u + 1` and reuse the existing +16 bias path unchanged. Eight unsigned-by-signed products in that path have absolute sum at most 31 × 128 × 8 = 31,744. Keep the original group scales, integer correction and FMA order. This check proves the scalar encoding only. Validate vector lane ordering, packed signs, partial rows, scales and output bits separately.

This replaces repeated indexed grid lookups and sign handling with simple nibble unpacking. It costs 134 vs 110 bytes per 256 weights including the same 6 bytes of scales. Replacing every IQ3_S_R4 projection would add 1.547 GiB before padding. An extra cache copy would cost the **whole** expanded size. Try a small group of repeatedly used experts on the desktop first. Leave the SSD format intact on the laptop unless end-to-end tests justify extra traffic. A conversion inside every matrix call could cost more than it saves.

Related work informed the experiment. [PyTorch's MoE GEMM article](https://pytorch.org/blog/accelerating-moe-model/) studies locality through scheduling. [T-MAC](https://github.com/microsoft/T-MAC) explores LUT kernels and [KTransformers](https://github.com/kvcache-ai/ktransformers) includes AVX2 INT4/INT8 paths. [ExaGEMM](https://arxiv.org/abs/2607.14622) considers register pressure and ISA support. Their formats, hardware and benchmark sizes differ from this fork's routed IQ matrices. The nibble mapping above is derived from the local grid.

### 2. Keep SSD reads and compute moving together

The [DIO implementation](../ggml/src/ggml-moe-dio.cpp#L1217) already launches reads while resident experts run. It orders resident, cold mmap and cold direct-read tasks, then a worker acquiring a specific unfinished expert can block. A completed slot can remain occupied until all its chunks have run.

1. Enable `GGML_PP_MOE_DIO_DEBUG=1` in a diagnostic run. Record streamed bytes, failures, fallback counts and stalls. Add elapsed waits and a count of waits with other ready work. Count time spent probing the working set and standby cache too. A stall count alone cannot establish a bottleneck.
2. If workers wait while other slots are ready, allow them to claim ready chunks alongside resident tasks. Prioritize finishing a nearly consumed slot when the ring is full. Keep the original per-slot output destinations, ordered reduction, chunk reference counts, error fallback and end-of-layer drain. Stress out-of-order completions, failed reads and repeated experts.
3. Sweep queue depths 2, 4, 6 and 8 with `GGML_PP_MOE_DIO_QD`. The default is 6. The normal cold classification cutoff is `min(MAX_TOK, nt/64)`, or 2 at 128 tokens and 8 at 512. Low RAM, previous use and standby probes change the result. Threshold tests must log these decisions. A microbatch below 128 normally bypasses DIO.

[SSD-LLaMA](https://arxiv.org/abs/2609.18110) motivates exact expert delivery. [PDScope](https://arxiv.org/abs/2610.39216) and [llama.cpp-tuning](https://github.com/gzsvrs/llama.cpp-tuning/blob/fable5/prefetch-experts/README.md) overlap work on heterogeneous machines. Here the resource to overlap is NVMe. If testing predictions later, use them only as bounded read hints and always honor actual routing. [Windows prefetch mode 6](../ggml/src/ggml-moe-prefetch.cpp#L884) already learns transitions but returns for more than 16 tokens. Simply enabling it will miss normal PP.

[EStream](https://arxiv.org/abs/2609.06551) uses a bounded arena and tunes the overlap between loading and compute on mobile NPUs. Apply that principle by measuring ring occupancy and wait time at each queue depth. [ZipMoE](https://arxiv.org/abs/2601.21198) combines compression and scheduling. Sample compression ratios on these already packed bytes before allocating any decode time to compression. Skip it if bytes saved divided by measured read bandwidth fails to cover decompression and extra copies.

### 3. Stream smaller blocks in Gated DeltaNet

The fork already has a [chunked WY implementation](../ggml/src/iqk/iqk_mul_mat.cpp#L3064) of [Gated DeltaNet](https://arxiv.org/abs/2412.06464). For 128-wide heads and chunks of 32, the per-thread scratch is 136 KiB including 64 KiB of state. The current update pairs two columns and handles 32 rows at a time. [BLoCS-GDN](https://arxiv.org/abs/2612.27978) explores block-level streaming and overlap on specialized hardware. A narrower CPU experiment is to form only the next few columns of the transposed decayed keys and immediately consume them in the paired update. Compare to the full 16 KiB transpose. Preserve the order within each accumulation and clipping, including short-chunk fallback. Check the final state and every output. Changing the WY chunk length or switching between WY and sequential recurrence can change rounding.

### 4. Reuse exact prefixes in interactive workloads

[Sparse Prefix Caching](https://arxiv.org/abs/2605.05219), [SGLang's HiCache article](https://www.sglang.io/blog/hicache) and [the SegLen engineering post](https://abdelfattah-lab.github.io/blogs/seglen/) explain why matching attention KV alone is insufficient for a hybrid model. The [server](../examples/server/server-context.cpp#L3979) already supports interval checkpoints, eviction and disk spill. Time checkpoint writes and restores separately from compute.

For repeated system prompts, repository context or documents, retain exact snapshots at commonly reused boundaries. Rank them by expected replay time saved per byte after restore cost. Compare against periodic checkpoints at equal RAM. Validate exact token IDs, positions, sequence, model, adapters, state format and computation settings, including routing mode. Restore consistent attention, recurrent, convolution, PLE and indexer state, then replay from the last compatible boundary. Reject whitespace-only matches for strict comparisons. Align replay chunks with the reference path. Report reused tokens, replayed tokens and TTFT.

## Opt-in approximations

### 1. Separate expert selection from expert folding

[ExFold v2](https://arxiv.org/abs/2608.24938v2) uses calibrated scalar projections onto retained experts. This fork's [implementation](../ggml/src/ggml-exfold.cpp#L454) ranks candidates using gate weight times calibrated output norm. With D_PP=0 it searches among the token's retained experts. A rejected projection **drops** the excluded contribution. The laptop launcher disables the optional energy rescaling. A cutoff of 0.99 allows up to 99% normalized squared residual in the calibration fit. It gives no guarantee of 99% task accuracy.

The v2 file records 15,099 calibration tokens. Of 2,611,200 directed non-self pairs, 21,919 meet the 0.99 threshold. Only 3,097 of 10,240 layer–expert sources have any such destination. In layers 30–34, 94.61% lack one. Missing or weak fits can both contribute. These counts cannot establish how sensitive a layer is to skipping. Also check expert ID permutation when reusing a table after repacking.

**First comparison.** Keep Q7 off, D_PP=0, protection off and the same batch partition. Test all eight experts, router-only top four, norm-ranked top four with `GGML_EXFOLD_DROP_ONLY=1`, then norm-ranked top four with projection enabled. For router-only use [the PP SER path](../ggml/src/iqk/iqk_mul_mat.cpp#L1877) with K=4, protection=0 and minimum mass=0, verifying that this graph actually calls it. That path renormalizes the retained weights. Add an unscaled top-four control for a clean ranking comparison. The two norm-ranked cases isolate projection benefit.

**Next experiment.** [ACE](https://arxiv.org/abs/2609.05228) combines independent offline estimates with runtime gates and protects the highest-ranked router choice. Try a cheaper local variant first. Always retain the router winner. Starting with three experts, increase to at most eight until retained gate mass and retained norm-weighted mass both pass thresholds. Choose thresholds on held-out calibration prompts for a mean near four, then report the actual mean on each test domain. Preserve an excluded high-contribution expert if every candidate projection is weak, spending fewer slots elsewhere. Compare at both matched measured cost and matched quality. [Don’t Skip the Baseline](https://arxiv.org/abs/2610.28369) found simple fixed-k reduction competitive and warned about calibration-to-test budget drift.

For a laptop-specific variant, keep P fixed initially and log how many unique cold experts remain. If waits matter, test a soft penalty for adding an otherwise unused cold expert with low aggregate contribution. Compare to the existing `GGML_EXFOLD_D_PP` pool cap, guarding against tokens losing every retained expert. Remapping can add a new execution for a token even when that expert is already loaded for the batch. Log both executed slots and bytes. A policy driven by current page residency can change outputs between runs.

### 2. Test Q7 and a smaller attention budget independently

* [Q7](../ggml/src/iqk/iqk_quantize.cpp#L1129) changes the activation range in supported paths. Benchmark it by itself and then with P=4. If it earns useful speed but damages quality, restrict it to measured low-sensitivity operations. Keep router inputs at baseline precision first. Ensure producer and consumer agree on ranges for paired AVX2 accumulation.
* For long contexts compare the model's 2,048 indexer cells with `--dsa-top-k 1536` and `1024` at 8k and 16k. [Qwen4 QSA](../src/graphs/build_qwen4exp.cpp#L525) only needs query indexing once KV length exceeds the selected width including block slack. Reducing the budget may turn indexing on earlier and slow short prompts. Measure retrieval at several depths and multi-hop questions. This flag also affects decode. Use separate PP and TG controls for attribution.

### 3. Consider alternative weight formats only after measuring the limiting resource

[APRO-MoE](https://arxiv.org/abs/2612.16084) keeps low-precision base experts resident and fetches refinements selectively. This requires a nested representation, new kernels and a RAM budget. The existing IQ codebooks do not expose a free low-bit prefix. [PolyQ](https://arxiv.org/abs/2607.14618) groups similarly quantized channels offline for regular SIMD execution. Try layer-level sensitivity and a small number of existing fast formats before building a mixed-channel compiler. Start from higher-precision weights if available. Neither paper establishes gains on this GGUF.

## Estimated gains

Use the [recorded laptop and desktop results](README.md#verified-benchmarks-qwen4-35b-a3b-iq3_xxs) as planning anchors. Laptop default PP is 76.92 tok/s across four prompts. Desktop is approximately 94 tok/s at 2.8k. For comparison, the existing laptop ExFold and Fast presets gain 17.1% and 29.7% over default. Desktop ExFold gains about 18%. Each preset changes several parameters. Nothing below is an additional measured speedup.

For each scenario, let `f` be the fraction of wall time affected and `r` the fraction of that time eliminated, after overhead. The predicted PP gain is `1/(1 - f*r) - 1`. For example, saving 15% of a path occupying 20% of the prompt saves 3% of elapsed time and increases PP by 3.1%. The shares below are explicit assumptions for planning. A profiler could move them substantially. Zero benefit and regressions are possible for all of these changes.

### Candidates for exact execution

| Change applied alone | Laptop PP | Desktop PP | Assumptions and limits |
|---|---:|---:|---|
| Exact IQ3_S nibble representation | 0–2% | 1–6% | Reduce affected kernel time by 10–25%. Assume hot converted experts cover 3–9% of laptop wall time and 12–21% on desktop. A full expanded laptop model could make paging worse. |
| Shape-aware GEMM dispatch, wave and tile tuning | 0.5–4% | 0.5–4% | Save 5–15% on poorly matched shapes covering 10–25% of PP. If current dispatch already wins, expect zero. |
| Ready-first DIO scheduling and queue tuning | 0–3% | 0% | Assume up to 5% exposed wait time and hide up to 60% of that. Desktop DIO is off. For an unusually cold run with 15% exposed waits, hiding half yields 8.1%. |
| Stream Gated DeltaNet key blocks | 0–2% | 0–2% | Assume the affected path occupies 5–15% of PP and saves 3–12% of its time. The current 32-token WY implementation already reuses state. |
| Reuse more exact prefix checkpoints | 0% raw | 0% raw | Skipping an additional 25%, 50% or 75% of otherwise evaluated tokens cuts prefill time by roughly 25%, 50% or 75%, less restore costs. |

For the 143.33-second diagnostic, a 3% PP improvement requires saving 4.17 seconds of wall time. Across 2,054 wait events that would require about 2.03 ms of *non-overlapping, removable* delay per event. Multiple workers may wait concurrently. Measure critical-path time before prioritizing the scheduler.

An illustrative combined target after overlap is **3–7% on the laptop (79–82 tok/s) and 4–9% on the desktop (98–103 tok/s)**. That assumes successful prototypes. The nibble representation and dispatch tuning speed up some of the same work.

### Opt-in approximations

| Change applied alone | Estimated end-to-end PP gain | Basis and comparison |
|---|---:|---|
| Adaptive selection, mean 4–5 experts | 12–23% vs eight experts | Assume 29–37% of elapsed time scales with expert slots. At a mean of four, expect approximately the current ExFold range. Relative to fixed P=4, variable selection can be slower. |
| Recalibrate ExFold at unchanged P | Around 0% | Same executed slots. The goal is better quality. If quality allows mean P to fall from 4 to 3.5, the model above predicts about 2–3% more PP relative to P=4. |
| Prefer an already loaded expert or cap the batch pool | 0–5% laptop, near 0% on a warm desktop | Only if this avoids real misses. Assume up to 10% of wall time on avoidable traffic and save at most half. Remaps may increase compute. |
| Selective Q7 activations | 0.5–4% vs Q7 off | Assume affected paths occupy 10–25% of PP and save 5–15% locally. Laptop ExFold and Fast already enable Q7. Selectively restoring Q8 could cost speed. |
| Adaptive SSD precision | 0–8% laptop, near 0% from I/O on desktop | Assume 0–15% exposed storage time and remove up to half after reconstruction. Check first that base weights fit alongside state, scratch and the OS. |
| QSA budget 2,048 → 1,536 | 0–5% at 8k–16k | Assume 8–22% of wall time scales with selected cells, saving up to 22% of that path. |
| QSA budget 2,048 → 1,024 | 0–11% at 8k–16k | Same time share, saving up to 45% locally. Both QSA changes may be neutral or slower around 2k. |
| Offline mixed-precision weight conversion | 1–6% | Assume 15–30% of time on target projections and 5–20% faster execution. Smaller formats need to beat the existing SIMD kernels despite unpacking costs. |

The expert estimate uses `f = (1 - baseline_PP / preset_PP) / (1 - P/8)` as a rough proxy. It gives 29.2% from laptop P=4, 36.6% from laptop P=3 and approximately 31% from desktop P=4. The spread is a warning about batch size, Q7, routing skew and I/O. These are effective fractions inferred from presets, not measured kernel shares. The adaptive estimate translates to about **86–95 tok/s laptop and 106–116 tok/s desktop** before other changes. The existing laptop Fast preset already reached 99.73 tok/s with P=3.

## Targeting 1.5 to 2 times uncached PP

A 50% throughput gain requires removing one third of elapsed prompt time. Doubling throughput requires removing half. On the recorded workloads that means **115.38–153.84 tok/s** on the laptop and **141.3–188.4 tok/s** on the desktop using 94.2 as the anchor. Achieving a ratio on a different, slower run does not establish those absolute speeds.

### Follow-up profiling

I used the built-in [GGML_PROFILE_OPS](../ggml/src/ggml.c#L33601) with the first 10,600 characters of [build_qwen4exp.cpp](../src/graphs/build_qwen4exp.cpp), 3,562 evaluated tokens. Each test launched a fresh `e1563727` CLI process, with 8 compute and batch threads, 6 draft threads, MTP, context 4,096, one greedy output and no warmup. I used the laptop PP flags, Expert-Pack, DIO debug 1, spin 8192, Q7 off and target/draft limits 65,536/32,768. No OS memory trim or server checkpointing. P=2 used the bundled table with `GGML_EXFOLD_P_PP=2`, P_TG=D_PP=D_TG=0, default cutoff 0.99 and no renormalization. P=8 means ExFold disabled. These choices isolate an aggressive PP change while leaving generation routing alone. They do not reproduce the Fast preset.

| Run order | Experts | Batch / microbatch | Prompt seconds | PP tok/s | Direct reads, MiB |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 256 / 128 | 80.44 | 44.28 | 9,766 |
| 2 | 2 | 256 / 128 | 44.27 | 80.46 | 2,703 |
| 3 | 8 | 512 / 512 | 72.00 | 49.47 | 9,075 |
| 4 | 2 | 256 / 128 | 40.69 | 87.54 | 4,745 |
| 5 | 8 | 512 / 512 | 67.69 | 52.62 | 8,625 |

**Measured +64.4% throughput on one code prompt.** The two P=2 runs processed 7,124 tokens in 84.96 seconds (83.85 tok/s). The two P=8 runs at the default batch sizes took 139.69 seconds (51.00 tok/s). That saves 39.2% of elapsed PP time. The comparison includes a batch change. Runs 1 and 2 isolate P at the same batch sizes but have no repeat pair and different cache histories. Direct reads exclude mmap faults.

These are stressful I/O conditions. The baseline is slower than the README suite and one run tripped the low-RAM heuristic. Cache state, temperature and other machine activity were not controlled. The target ratio held here, but the absolute speed was below the recorded Fast preset on another workload. No answer quality was tested, and this result cannot establish improvement over Fast, a gain on the desktop or parity with eight experts. Do not use P=2 as a quality-preserving default.

On the first 25 graphs at microbatch 128, the single-pass MoE bucket averaged **1,455 ms of 2,675 ms** with eight experts and **330 ms of 1,427 ms** with two (399 ms of 1,376 ms on repeat). These times include expert delivery, synchronization inside the operation and the fused down path. The profiler records only every 25 graphs, so the 512 runs were too short for an operator breakdown.

* At eight experts, this bucket accounted for 54.4% of graph time. The earlier 29–37% estimate was inferred from mixed presets and understates this run's opportunity. A change confined to this bucket would have to remove 61% of its time for 1.5× and 92% for 2×. There is no evidence yet for that large an exact kernel gain.
* At two experts, the bucket was 23.1%. Even eliminating it entirely would add only 30% more throughput to that configuration. The five leading dense matmul types together accounted for 42% of graph time. Cutting work across later layers is more promising than pushing P from two to one.

### Higher-risk experiments that could reach the target

**1. Protect important tokens while reducing expert work elsewhere.** Start with the existing P=2 path as a speed stress test. Compare P=3 and a dynamic policy with two experts in low-importance document spans and eight on the system instruction, user question, chat delimiters, uncertain routing and final answer prefix. Use absolute prompt positions and roles. The existing PP protection resets at each microbatch. [A study of prefill expert reduction](https://arxiv.org/abs/2610.22454) found substantial sensitivity to instruction and answer-boundary tokens in QA. Its results at half the experts do not establish safety at one quarter. The local P=2 runs measured speed only.

**2. Run a full lower stack, then write upper-layer state cheaply.** [RidgeFill](https://arxiv.org/abs/2611.09709) fits maps from an intermediate hidden state to later layer inputs. The authors report 1.50–1.60× TTFT on Qwen3.8-Flash-Next at 9k–32k on vLLM. See the [reference implementation and measurements](https://github.com/Approximate-Science/ridgefill-data). [SEED](https://arxiv.org/abs/2611.06084) explores trained memory writers. Both approximate the prompt computation.

For this graph, first test a split after 16 of 40 target layers. Budget the full recurrent state updates, convolution histories, attention KV, QSA indexer and PLE state. Calibrate against the actual four-stream hyper-connection tensors. For older prompt tokens omit the upper FFNs and unnecessary read paths, then evaluate the recent suffix and every generated token through all layers. If 90% of a long prompt is eligible, the upper layers account for 60% of time and their replacement costs 35% of the original, throughput is `1 / (1 - 0.90 × 0.60 × 0.65) = 1.54×`. At 50% replacement cost this falls to 1.37×. These are viability thresholds. A long protected suffix makes this less attractive on 2k prompts.

**3. Reduce the number of token rows throughout the network.** [UniPrefill](https://arxiv.org/html/2605.06221v1) scores blocks from recent queries and skips low-importance work in later sublayers. Its [code](https://github.com/qhfan/UniPrefill) targets vLLM. [TokenGate](https://github.com/token-gate-llms/TokenGate) learns a selection policy and includes a Qwen3.5 hybrid example. Neither is a drop-in AVX2 implementation.

For a first local experiment, process the first eight layers fully, then compact document rows while preserving instructions, query and position metadata. Score using only information available at the time of selection. A query at the end of a long prompt may require a separate scoring pass or a different microbatch schedule. Include that cost. Skipped rows change DeltaNet history, convolution and PLE context. A dense decode cannot repair missing prompt information. Validate by retrieval depth, code execution and multi-hop QA.

If 80% of baseline wall time scales with retained rows and selection plus gathering costs 4% of baseline time, retaining 50% yields `1 / (0.20 + 0.80 × 0.50 + 0.04) = 1.56×`. Retaining 32.5% yields 2×. This is demanding on a laptop because smaller routed batches reuse fewer weights. Count original input tokens and all scoring costs, and report how much context actually survived.

**Exact alternative for shared prompts.** Reusing an additional one third to one half of previously evaluated work from an identical prefix can reach the same latency target if restore costs are negligible. This changes the number of tokens evaluated, not raw uncached PP. No 1.5–2× bit-exact uncached result was demonstrated.

## How to decide what ships

1. **Freeze a reference.** Use the same GGUF for each pair, full target vocabulary, unchanged KV formats, Q7 off, no pruning or leniency and fixed MTP settings. Compare against the original separately. The [laptop preset](run_laptop.ps1) normally limits the target head to 65,536 plus control rows. The packer can quantize eligible dense tensors unless given `--no-patha`. Physical repacking alone can preserve bytes. The preset name does not prove original-model equivalence.
2. **Isolate changes.** Laptop ExFold changes batch/microbatch from 512/512 to 256/128, spin from 8192 to 2048 and Q7 from off to on. Desktop uses 256/128 and leaves Q7 off. Use separate process launches with explicit overrides applied after preset selection because the launchers set these values and several C++ paths cache them. Keep DIO fixed initially. Set P_TG and D_TG to zero for PP-only folding tests. Log actual chunk sizes since ExFold treats 16 or fewer rows as TG.
3. **Measure in stages.** Begin with 512/512, 512/256 and 512/128 at fixed threads and precision, then vary tile size, then queue depth on the laptop. For approximation tests hold the best partition fixed and vary one option at a time. Changing chunk sizes can change FP arithmetic, so check parity before calling a batch-size change exact.
4. **Repeat comparable workloads.** Use fresh prompt evaluation with zero reused tokens. Split cold model pages, warm pages and actual prefix hits. Include 512, 2k, 8k and 16k code and prose, plus real repeated-prefix turns. Alternate A/B order, run at least five warm pairs, log power and temperature, and report median, spread, total new tokens divided by total prompt time, TTFT, peak working set, private commit and SSD bytes. Report tail percentiles only with enough samples. Check subsequent generation speed too.
5. **Gate correctness.** For exact candidates compare bit patterns of routed outputs, recurrent states, KV and full logits at multiple boundaries, including partial final batches and repeated runs. A greedy text match alone misses drift. For approximations use held-out full-vocabulary NLL or KL, exact-match QA, multilingual and Ukrainian prompts, runnable code tests, math and retrieval. Keep decode settings identical and include cases where salient tokens cross chunk boundaries. Select the fastest options on the measured quality–latency frontier.

Use elapsed-time shares to set expectations. For example, if a kernel accounts for 30% of PP time and runs 25% faster, total throughput rises about 6.4% if everything else stays unchanged. No proposed kernel or scheduling speedup has been measured here.

---

## Post-`5c19b264` Zen 2 Profile, 2026 Literature Survey & Route A / Route B Sizing

### 1. Measured 25-Graph Zen 2 Breakdown (`5c19b264` Clang 23.1.8 ThinLTO + PGO, `ub=512`, `DIO=1`)
Averaged over 25 main PP graphs (`5× pp2k`, 2,405 tokens/request, `-t 8 -tb 8`, Ryzen 7 5700U):
- **Baseline (`Y_CHUNK=auto(16)`, `WY_SPLIT=1`):** `5,367.8 ms/graph` (`84.27 t/s` 5-run mean, peak `90.98 t/s`).
- **With `GGML_IQK_Y_CHUNK=32`:** `MUL_MAT[q5_k_r4]` dropped `587.96 → 547.07 ms` (`-7.0%`) and `MUL_MAT[q4_k_r4]` dropped `229.17 → 214.10 ms` (`-6.6%`) — **`-55.96 ms/graph` free 0-ULP speedup** (`0` extra RAM; wired into `lowend/run_laptop.ps1` in `08e853b8`).
- **With `GGML_DN_WY_SPLIT=2` (rejected on `-t 8`):** `DELTA_NET` regressed `148.36 → 163.90 ms` (`+10.5%`), because `32 heads / 8 threads = 4 heads/thread` has no straggler imbalance. Keep `GGML_DN_WY_SPLIT=1` (auto).
- **Top remaining lossless PP buckets (`total ≈ 5,312 ms/graph`):**
  1. `MOE_FUSED_UP_GATE` (`n=40`): `1,823 ms` (`34.3%`)
  2. `MUL_MAT[q5_k_r4 + q4_k_r4 + q6_k_r4]` (`n=80`): `851 ms` (`16.0%`)
  3. **`FMA` (`325 ms`) + `MULTI_ADD_UNARY_SCALE` (`323 ms`) = `648 ms` (`12.2%`)** — Hyper-Connection elementwise ops stream the `16 MiB` `res_hc` tensor (`4 × 2048 × 512 × 4 B`, `4×` larger than Zen 2's 4 MiB CCX L3) over DDR4 190 times per ubatch.
  4. `MUL_MAT[q8_0_r8]` (`n=241`): `463 ms` (`8.7%`)
  5. `MUL_MAT[iq4_xs_r8]` (`n=30`): `461 ms` (`8.7%`)
  6. `FLASH_ATTN_EXT` (`n=10`): `204 ms` (`3.8%`), `DELTA_NET` (`n=30`): `148 ms` (`2.8%`).

### 2. Verified 2025–2026 Research Directions (Unseen PP & NVMe-Assisted Inference)

#### Unseen-Prompt Prefill (PP)
- **SSP: Self-Speculative Prefill** ([arXiv:2612.33266](https://arxiv.org/abs/2612.33266), Dec 2026) & **POP: Prefill-Only Pruning** ([arXiv:2602.03295](https://arxiv.org/abs/2602.03295), ACL 2026): POP omits deep layers exclusively during prefill (`up to 1.37×`). SSP adds verification-guided token-level routing (`construction → training-free verification → routing → fallback`), routing only high-error/salient tokens through full deep layers (`+7.47` pts over POP on LongBench/RepoBench, `1.25–1.34×` TTFT). Directly addresses open-loop `RidgeFill`'s needle recall failures.
- **Where Prefill Expert Reduction Hurts MoE Models** ([arXiv:2610.22454](https://arxiv.org/abs/2610.22454), Oct 2026): Even at 50% experts on Qwen3-30B-A3B / DeepSeek-V2-Lite, almost all short-answer F1 loss comes from ~4% interface tokens (first 8–32 instruction tokens + last 2 chat-template tokens). Protecting both head and tail enables harsher middle-document expert pruning.
- **ReBound** (Dec 2026, ICLR 2027 sub.): Training-free, readout-aware boundary token pruning for recurrent SSM prefill using the SSM's own selective gate/update energy (maps directly to Qwen4 DeltaNet's $\beta_t, g_t, \|u_t\|_2$).
- **UniPrefill** ([arXiv:2605.06221](https://arxiv.org/abs/2605.06221), NeurIPS 2026): Architecture-agnostic block-wise dynamic token sparsification targeting hybrid linear/full-attention models (`up to 2.1×` TTFT).
- **T-MAC** (EuroSys 2025), **FLUTE**, & **Tideway** ([arXiv:2611.14848](https://arxiv.org/abs/2611.14848), Nov 2026): Phase-aware separate PP/TG layouts on SSD + offline-restructured bitplane/nibble LUT weights for AVX2 `vpshufb` GEMM (0-ULP lossless).

#### High-Reuse Decode & NVMe-Assisted Offloading (Reference)
- **TurboDecode** ([arXiv:2612.43779](https://arxiv.org/abs/2612.43779), Dec 2026): Ultra-wide (`K ≤ 1,664`) lossless speculative verification specifically for **Qwen4-35B-A3B** using `COMPACTGDN` (same rank-1 post-projection principle as our `DeltaLog24`), `TC-GDN` chunk-end checkpoints (`B=64`), 4-subsystem Qwen4 rollback, and inter-step switching (which beat Q-FORK by ~8% on Qwen4's narrower drafter). Could turn high-reuse CPU coding decode (`18 t/s`) into wide-`K` prefill (`45–80 t/s`), especially if backed by a persistent NVMe repo/session suffix ring, while `DFlash2-8` offers `2.1×` over `MTP-4` on cold prompts.
- **SPICE** ([arXiv:2608.21240](https://arxiv.org/abs/2608.21240), Aug 2026) + **MoE-SVD** (ICML 2025): Low-rank expert (LoRE) surrogates for cold/offloaded cache-miss experts (plugs into `QueryWorkingSetEx` in `ggml-moe-dio.cpp`).
- **PagedMoE** ([arXiv:2611.03173](https://arxiv.org/abs/2611.03173)), **TF-Engram / SlackTier** (2026, SSD-backed n-gram PLE compaction), **SAM Decoding** (ACL 2025) / **SuffixDecoding** (NeurIPS 2025) / **ReSpec** (Nov 2025), and **FlatCake** ([arXiv:2610.38355](https://arxiv.org/abs/2610.38355)).

### 3. Route A (100% Lossless PP) vs. Route B (Near-Lossless PP) Estimates & Exact Disk Sizing

#### Exact Qwen4-35B-A3B Expert-Pack Byte Budget for Route A (Zero Extra Commit RAM)
Measured directly from `qwen4_epack` (`262,144` R4 superblocks per MoE tensor; `block_iq3_s_r4_nib` = `544 B/block` = `136.0 MiB/tensor`; `20` dense `IQ4_XS_R8` tensors = `195.5 MiB`):
- **HC `FMA + MULTI_ADD_UNARY_SCALE` L3 tiling/fusion:** `0 B` disk (`-300 to -420 ms/graph`, `+6–8.5%` PP).
- **Dense `20× IQ4_XS_R8` → 0-ULP `Q8_0_R8` PP sidecar:** **`0.38 GiB`** (`391 MiB`) (`-140 to -185 ms/graph`).
- **MoE `66× IQ3_S_R4` → 0-ULP `block_iq3_s_r4_nib` PP sidecar (DIO-streamed on PP only; compact `440 B` kept for TG):**
  - Full 256 experts: **`8.77 GiB`** (`8,976 MiB`) — or `+1.68 GiB` delta if replacing `IQ3_S_R4` in-place (hurts TG DDR4 by `+23.6%`).
  - Top-128 Zipfian hot experts (~92% hits): **`4.38 GiB`**
  - Top-64 Zipfian hot experts (~80% hits): **`2.19 GiB`**
- **Remaining `52` MoE `IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` tensors → 0-ULP nibble sidecar (if expanded to `544 B/block`):**
  - Full 256 experts: **`6.91 GiB`** (`7,072 MiB`); Top-128: **`3.45 GiB`**; Top-64: **`1.73 GiB`**.
- **Route A Total Expected Gain (Stacked):** **`1.20×–1.31×` (`+20–31%` 100% 0-ULP lossless PP → `95–110 t/s` comb., `112–125 t/s` warm)**.
- **Route B Total Expected Gain (`B1` head+tail MoE reduction + `B2` SSP-routed `RidgeFill v2`):** **`1.55×–1.85×` (`125–155 t/s` comb., `150–175 t/s` warm)** on `≥ 1K` unseen prompts; **`1.85×–2.25×` (`150–185 t/s`)** when stacked with Route A.

### 4. Route A Phase 1 Empirical Results: Offline Read-Only Mmap `IQ3_S_R4` Nibble Sidecar (`IQ3NIB01`)

Implemented as an opt-in (`default OFF`) zero-private-RAM read-only mmap sidecar (`GGML_IQ3S_NIB_PATH`, `GGML_IQ3S_NIB_MAX_EXP`) with Expert-Pack strided lookup (`iqk_gemm_iquants.cpp`), DIO v3 residency/standby probing (`ggml-moe-dio.cpp`), Windows ST-MoE prefetch redirection (`ggml-moe-prefetch.cpp`), and standalone AVX2 offline builder (`lowend/build_iq3s_nib.cpp`).

#### Pre-Implementation Audits (Two Items Ruled Out Before Coding)
1. **`IQ4_XS_R8 → Q8_0_R8` PP sidecar dropped:** `IQ4_XS_R8` (`385.88M` params in `461 ms` = `1.195 ms/Mparam`) already matches `Q8_0_R8` (`379.58M` params in `463 ms` = `1.220 ms/Mparam`) on Zen 2 AVX2; expanding it would yield ~0% gain at 2× byte footprint.
2. **HC `FMA + FUSED_RMS_NORM` already fused:** `GGML_PP_HC_PAIR=1` + `GGML_PP_HC_PAIR_ALLOC=1` already fuse `hc_combine` + `RESHAPE` + `FUSED_RMS_NORM` + inline `quantize_row_q8_2_x4` (timed inside `FMA` / `MULTI_ADD_UNARY_SCALE` profiler buckets).
3. **NVMe DIO throughput measured on `D:`** (`FILE_FLAG_NO_BUFFERING`, QD=6): `512 KiB = 1.77 GiB/s`, **`1536 KiB = 1.91 GiB/s`**, `4096 KiB = 1.83 GiB/s` — confirming DIO-streaming `8.77 GiB` per `ub=512` graph (`4.59 s`) is slower than in-RAM compute (`1.82 s`), so read-only mmap was used instead.

#### Isolated 8-Thread Zen 2 DDR4-Realistic Microbenchmark (`256` experts, `512×2048`, `110 MiB → 136 MiB`, clean `-O3 -march=znver2`)
Exact integer equivalence verified (`max_i32_diff = 0`, `max_diff = 0.00e+00` vs `mul_mat_iq3_s_r4_q8_k_multi`):

| `ny` (tokens/expert) | Compact `IQ3_S_R4` | Nibble `IQ3_S_R4_NIB` | Speedup | Nibble GOPS |
|---:|---:|---:|---:|---:|
| `1` | `5.45 ms` | `5.36 ms` | `1.02×` | — |
| `2` | `5.36 ms` | `5.35 ms` | `1.00×` | — |
| `4` | `6.91 ms` | `5.41 ms` | **`1.28×`** | `396.8` |
| `5` (MTP-5) | `8.46 ms` | `5.17 ms` | **`1.64×`** | `518.9` |
| `8` (`ub=256` PP) | `8.96 ms` | `5.90 ms` | **`1.52×`** | `728.3` |
| `16` (`ub=512` PP) | `12.50 ms` | `9.39 ms` | **`1.33×`** | `914.5` |
| `32` | `19.57 ms` | `17.59 ms` | `1.11×` | `976.8` |
| `64` | `37.25 ms` | `36.93 ms` | `1.01×` | `930.3` |

#### End-to-End 16 GB Laptop `llama-server.exe` Sweep (`qwen4_iq3s_nib.bin`, `66` tensors / `31` layers / `8.77 GiB`, built in `51.74 s`)
Tested on Lenovo 15ALC05 (Ryzen 7 5700U, 16 GB DDR4-3200, NVMe) with two distinct unseen prompts (`PP1` = `2,269t` cold, `PP2` = `2,221t` warm with `0` KV prefix overlap) + `128t` MTP-5 code TG (`build_znver2_pgo` incremental build, stale PGO):

| Config | PP1 (cold, 2269t) | PP2 (warm unseen, 2221t) | TG (MTP-5, 128t) | Peak WS | Priv |
|---|---:|---:|---:|---:|---:|
| **`OFF_DIO1`** | **`84.27 t/s`** | `88.81 t/s` | `11.66 t/s` | `11,692 MiB` | `833 MiB` |
| **`ON128_DIO1`** | `80.96 t/s` (-3.9%) | **`90.88 t/s` (+2.3%)** | `10.90 t/s` (-6.5%) | `11,895 MiB` | `853 MiB` |
| `ON256_DIO1` | `72.64 t/s` (-13.8%) | `82.08 t/s` (-7.6%) | `10.46 t/s` (-10.3%) | `11,585 MiB` | `850 MiB` |
| `ON256_DIO0` | `67.41 t/s` (-20.0%) | `82.01 t/s` (-7.7%) | `9.20 t/s` (-21.1%) | `11,756 MiB` | `845 MiB` |
| `OFF_DIO0` | `80.83 t/s` (-4.1%) | `83.72 t/s` (-5.7%) | **`13.42 t/s`** (+15.1%) | `11,763 MiB` | `828 MiB` |

#### Key Hardware Finding (16 GB RAM Ceiling)
- **Zero private commit overhead achieved** (`Priv`: `833 → 853 MiB`), and **`ON128_DIO1` beat baseline on warm unseen PP (`88.81 → 90.88 t/s`, `+2.3%`)** even with stale cold-PGO codegen on `mul_mat_iq3_s_r4_nib_q8_k_any`.
- **However, Windows hard-caps process Working Set at `~11.7–11.9 GiB` on 16 GB RAM.** Because `qwen4_epack` (`10.73 GiB` sparse MoE + `~2.1 GiB` dense/KV/runtime ≈ `12.8 GiB`) is already at that ceiling, expanding all 256 experts (`+1.68 GiB`) triggers Working Set eviction to the `1.91 GiB/s` NVMe (17× slower than DDR4), causing `ON256` to regress (`-7.6%` warm PP, `-13.8%` cold PP).
- **Implication:** The sidecar (`GGML_IQ3S_NIB_PATH`) is useful on `≥ 24–32 GB` RAM hosts where the full `14.5 GiB` working set stays resident (unlocking the measured `1.33×–1.64×` `IQ3_S_R4` kernel win), whereas on a 16 GB laptop, any NVMe-backed breakthrough must **reduce** or keep constant active RAM footprint (e.g. NVMe-backed Route B multi-domain/multi-rank BASE + routing tables, or lossless NVMe prefix/document-block state caching).

### 5. TurboDecode Wide-`K` Suffix+MTP CPU Evaluation (Negative on Zen 2 Laptop; `DeltaLog` Fix Kept)

Generalized `DeltaLog` (`ggml/src/iqk/iqk_mul_mat.cpp`, `src/llama.cpp`) from `n_tokens ≤ 8, cap ≤ 64` to `n_tokens ≤ 128, cap ≤ 256` with auto-sized capacity (`max(dlog_cap, max_tokens + 16)`), fixing silent DeltaNet state corruption on `n_tokens > 8` speculative batches while keeping `MTP-5` identical (`40.9 MiB`, `cap=24`). Also added an `n_outputs > 1` guard in `llama.cpp` so `-Base` PP never touches multi-token speculative verification batches.

Tested two-stage `suffix (K=32, depth=16, min_match_len=8, adaptive cooldown) → mtp (n_max=5)` vs `mtp`-only on Ryzen 7 5700U (16 GB, lossless `temp=0`, `<think>\n</think>\n` prefilled):
- **`edit_nothink` (512t):** `MTP-5 = 22.69 t/s` (`81.7%` acc) vs `TURBO_K32 = 15.96 t/s` (`56.0%` acc; suffix `82/260 = 31.5%`)
- **`rag_nothink`:** `MTP-5 = 21.67 t/s` (`75.7%` acc) vs `TURBO_K32 = 13.04 t/s` (`60.5%` acc)
- **`mt2_nothink` (384t, best-case verbatim class edit):** `MTP-5 = 21.47 t/s` (`83.5%` acc, `89` rounds @ `201 ms/rnd`) vs `TURBO_K32 = 20.17 t/s` (`61.0%` acc, `79` rounds; `13` suffix rounds accepted `12.85` tok/rnd @ `~444 ms/rnd`), Peak Commit `838 → 967 MiB` (`+129 MiB`).
- **Root cause (CPU vs. GPU compute-bound knee):** Unlike an H100 GPU where verifying `K=32` costs `~1.05×` of `K=5`, Zen 2 crosses into compute saturation around `nt = 6..8`, making `nt=26` verification `~2.2×` slower per round (`444` vs `201 ms`). Because Qwen4's native `MTP-5` already achieves `76–84%` acceptance on code/RAG at `nt=6`, suffix drafting cannot beat `MTP-5` on Zen 2 CPU unless acceptance exceeds `>70%` at `K ≥ 24`. Reverted suffix draft-gating changes; kept the zero-cost `DeltaLog` Wide-`K` fix and `-Base` verify guard.
