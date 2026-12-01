# Q4INT: running without NVFP4 (the q4int backend)

**The R\* bundles are the ones shipped for the NVFP4 checkpoint, used unchanged.** Nothing was made or adjusted for
the checkpoint served here, a 4-bit integer build of the same model by a different producer. The prediction is read
from this checkpoint's own activations and applied to its own experts; §5 measures whether the model still solves
the benchmark on the experts it names.

Q4INT names the 4-bit integer quantized build of the model (compressed-tensors W4A16) and its serving path; in the
code the backend is `q4int` (`apareto_loader/backends/q4int`), the profile `code-8gb-q4int`.

The release is built and measured on SM120 cards with the NVFP4 checkpoint. This page covers serving the same
system on a GPU without FP4 hardware, with a Q4INT checkpoint: what stays the same, the design choices that differ
and the measurements behind them, the memory budget of an 8 GB card, how it was verified, and the LiveCodeBench
results. Everything was measured on one machine:

| | |
|---|---|
| GPU | RTX 3070 Ti, 8 GB (7,840 MiB addressable), compute capability 8.6, PCIe 3.0 x4 |
| CPU | Intel i5-6400, 4 cores, AVX2/FMA, no AVX-512 |
| host RAM | 30 GiB DDR4-2133 |
| checkpoint | `qda-lab/QDA-Qwen3.6-35B-A3B-W4A16`, revision `04f4e87a`: compressed-tensors pack-quantized Q4INT, asymmetric, groups of 128 (experts and most linear layers; `lm_head`, embeddings, routers and shared experts bf16) |
| software | stock vLLM 0.27.1 and the pins of `requirements.lock`, as on SM120 |

Labels as everywhere in this repository: **measured** (with the number of boots), **predicted**, **assumed**.

## 1. What stays the same

Selection and decode are the release's: R\* selects the keep-set at the end of prefill from the same bundles
(`artifacts/code/*`) with the same per-layer quota, midrun refreshes every 1,056 thinking tokens, the answer
keep-set at `</think>`, the rescue rule with the code profiles' setting, the nudging ladder. Decode computes the
keep-set and the rescued picks, nothing else. The server, scheduler, worker, stores, host tier and runners are the
same code. The checkpoint is chosen by its expert tensors (40 layers × 256 experts is the only requirement), never by
its name.

## 2. What differs: the expert backend

Everything that depends on how the experts' weights are stored, or on the GPU that computes them, sits in one
backend per weight format (`apareto_loader/backends/<format>/`, interface in `backends/base.py`); the rest of the
code never branches on the format. The backend is chosen once at boot from the checkpoint, checked against the GPU
and against the layer store's transform, and bound: the bank engine calls its methods directly, so the decode CUDA
graphs capture the backend's kernels.

| | `nvfp4` | `q4int` |
|---|---|---|
| checkpoint experts | NVFP4: E2M1 values, FP8 scale per 16, FP32 global scale | Q4INT: bf16 scale and 4-bit zero point per 128 |
| GPU | SM120 (FP4 tensor cores) | compute capability 8.0 or newer |
| GPU expert kernel | patched FlashInfer CUTLASS, FP4 activations | Triton, bf16 activations |
| CPU expert kernel | AVX2, int8 activations | AVX2, int8 activations |
| expert record | 1,769,984 B | 1,634,304 B |

### Why a Q4INT checkpoint

On a card without FP4 tensor cores, NVFP4 weights would be computed as weight-only anyway (dequantized to bf16 in
registers, as vLLM's Marlin fallback does); what decides speed is the bytes moved. The Q4INT build carries 8% fewer
bytes per expert (1,634,304 vs 1,769,984), so about 8% more experts fit in the same memory. The cost: results
are not on the reference's checkpoint (§6).

### The record layout (`int4_kr_v2`)

The layer store holds every expert in the layout its kernels read, built once by `setup/build_stores.sh`
(`backends/q4int/layout.py`): the checkpoint's own bytes, reordered, nothing requantized.

- **Group-major:** for each group of 128 inputs, all output rows are contiguous (`w [G, N, 64]` bytes), so a GEMV
  reads one group's activations once and the weights as one stream. Measured on the 3070 Ti (one token's 8 picks,
  13.07 MB, CUDA graphs): 41.3 µs with this layout against 93.1 µs on the checkpoint's row-major layout, 2.25×.
- **Nibbles j | j + 16 per 16-byte block:** one mask or one shift gives 16 consecutive values, so the CPU's integer
  dot needs no shuffle. Same bytes as the plain order.
- **Gate rows, then up rows** in `w13` (the model's order). Interleaving gate and up per block of 16 rows was
  measured as well: 37.8 µs against 37.9 µs with the fused kernel. It gains nothing, so the plain order stays.
- Scales bf16, zero points two rows per byte; the three `weight_shape` tensors are checked at build time and not
  stored.

Checked by `tests/q4int/test_store.py`: checkpoint → record → checkpoint byte-exact, the record's dequantized
weights bit-equal to compressed-tensors' own decompression (two independent paths), 2,400 single values against the
documented formula, and a built store read back over all 40 layers.

### GPU kernels (`backends/q4int/kernels.py`)

One entry point behind the bank engine's `run()`, both paths reading experts through the layer's slot table
(router id → bank slot):

- **Decode** (up to 16 token rows, CUDA-graph safe): gate/up with the SiLU fused, one program per (pick, rows); down
  per pick; the token's 8 picks summed in fp32 and written once. An expert absent from the bank is read from its
  pinned host record when the host table names it. Measured: 40.3 µs per layer per token with all 8 picks in the
  bank. Splitting down per pick instead of looping the picks inside one program took it from 59.9 to 40.3 µs (more
  programs for the 48 SMs).
- **Prefill** (the layer's experts all in the bank): pairs sorted by router id with vLLM's own
  `moe_align_block_size`, then grouped GEMMs over dequantized tiles with `tl.dot`. Measured: 5.45 ms per layer per
  1,024 tokens.
- Arithmetic A16: bf16 activations, fp32 sums, weights `(q − z) × s` as compressed-tensors forms them. Against a
  float64 reference: 2.5e-3 to 4.4e-3 of the largest output (`tests/q4int/test_kernels.py`).
- vLLM's own placeholder expert layer is built with its Marlin backend (`VLLM_MOE_BACKEND`); it computes nothing.

### CPU experts (`backends/q4int/cpu_kernels/`)

Keep-set experts that are not in GPU memory, and most rescued picks, are computed on the CPU while the GPU runs the
layer's other experts, by the release's CPU-expert server (`vllm027/cpu_experts.py`), with the backend's arithmetic:

- activations quantized to int8 per group of 128, `maddubs` integer dots, the zero point kept exact;
- blocks of 64 rows with the groups in the outer loop (one contiguous 4 KB run per group), the weights read once
  for all token rows that named the expert;
- eight rows' integer dots reduced into one vector before the scales, zero points and the float conversion are
  applied, once per eight rows; the next group's run, in another page where the hardware prefetcher stops, fetched
  line by line while the current group computes. `tests/q4int/test_cpu_block.py` checks the block against the
  row-by-row loop it replaced on real records of all 40 layers: at most 9.0e-7 of the largest output (limit 1e-4);
- the GPU fallback after a timeout reads the record over PCIe in fp32.

Against float64: the CPU kernel 1.8e-2 of the largest output (int8 activations), the fallback 3.0e-3 to 4.7e-3
(`tests/q4int/test_cpu_experts.py`). Measured with 3 cores: 93 µs for one expert per layer call, 278 µs for four,
1,077 µs for eight. With all 4 cores every call took about 6 ms, whatever the number of experts: the server's
threads spin, and the process's own GPU-feeding thread lost its core. On a 4-core CPU the CPU experts therefore get
3 cores (`cores=auto:3`).

### Toolchain

The CPU-expert module compiles a CUDA file; it needs an `nvcc` of torch's CUDA major version (13). Without a
system CUDA 13 toolkit, the compiler that `requirements.lock` already installs into the venv
(`nvidia-cuda-nvcc`) is used, through symlinks in `$APARETO_HOME/cuda13`. No system install is needed.

## 3. Memory budget of an 8 GB card at 64k context

Profile `code-8gb-q4int` (`config/profiles.json`). The context is the reference's, 65,737 tokens; about half of the
flip24 requests think past 60,000 tokens, so a 32k context would cut them off.

```
physical                                                     8,192 MiB
├─ driver reserved                                             352 MiB   measured
└─ addressable                                               7,840 MiB   measured

 at the peak, with the token-embedding table in pinned host RAM (embed_on_host, the profile's setting):
 dense weights on the GPU                                   ~1,897 MiB   arithmetic
   lm_head 970 · DeltaNet 508 · shared experts 241 · attention 135 · norms, routers 40
   (embed_tokens, 970 MiB, in pinned host RAM, read by the GPU over PCIe)
 expert bank: 2,300 slots × 1,634,304 B                      3,585 MiB   measured
 KV cache + DeltaNet state, 65,737 tokens, bf16              1,335 MiB   set (1,400,000,000 B)
 CUDA context, workspaces, compile state, activations,        ~950 MiB   derived (the remainder at the peak)
   CUDA-graph pools, CPU-path buffers
 free at the peak                                           61–71 MiB    measured, 3 boots
```

With the table on the GPU (the setting of the flip24 seeds 42 and 1234), 4,239,523,840 B were free after the dense
weights and the bank held 1,680 slots, with 49 to 63 MiB free at the peak over 7 boots. Moving the table released
1,551,892,480 B: its own 1,017,118,720 B and allocator blocks left from loading the weights.

How the bank size was found: boot with stress requests that reach the worst moments (full 1,024-token prefill
chunks, two midrun refreshes, the `</think>` swap, a 31,046-token prompt), read the free memory at the peak from the
allocator's counters (`APARETO_MEMORY_STATS`) and NVML, and add slots until about 50 MiB remain (the margin, below, is 40 MiB). The two agreed to
the MiB; vLLM's own startup profile is far more pessimistic and is not used as a limit (as on SM120).

The free memory varies between boots, not within a run: the allocator's reserved peak stays at its level after
startup (the KV cache is reserved at boot, the CUDA-graph pools are fixed after capture), and both 8-hour flip24 runs
ended with the 61.1 MiB they had after the first request. Over 7 boots with 1,680 slots (table on the GPU) the
minimum was 49.1 to 63.1 MiB; over 3 boots with 2,300 slots (table in host RAM), 61.1 to 71.1 MiB. The launcher stops the server when the sampled NVML peak passes the addressable memory minus
`gpu_margin_bytes` (`scripts/serve_bank.py`), so the margin has to sit below that spread: with 50 MiB one boot was
stopped at 49.1 MiB; the profile uses 40 MiB.

The KV cache of this model, in vLLM's layout: ten pools, each shared by one full-attention layer and three DeltaNet
layers, in blocks of 1,114,112 B (the DeltaNet state's size). DeltaNet takes one block per layer and request at any
length; full attention holds 544 tokens per block in bf16, and vLLM keeps one block back (its null block). So one
request at full length needs (4 + ⌈context / 544⌉) × 10 × 1,114,112 B: 746.5 MB at 33,737 tokens, 1,392.6 MB at
65,737, which the 1.4 GB of the bf16 profiles hold with less than one block to spare. The server refuses at boot a
KV cache smaller than that (`vllm027/kv_fit.py`): vLLM's own check leaves out the null block. An FP8 KV cache for
the full-attention layers only (the DeltaNet state stays bf16, its errors would accumulate) holds 1,072 tokens per
block of 10 × 1,097,728 B: 66 blocks, 724.5 MB for 64k tokens. On sm_86 it changes vLLM's attention backend to
FlashInfer; with its workspace cut to 64 MiB the profile `code-8gb-q4int-fp8` fits 2,626 slots with two requests
(§5). The flip24 runs of §5 had 65 blocks and 2,630 slots, one block short of a full-length request.

Host RAM: the host tier pins the whole Q4INT store (15.6 GiB) and, with embed_on_host, the embedding table
(0.95 GiB); the server's peak was 22.6 GB (21.4 to 21.5 GB with the table on the GPU).

### The token-embedding table in host RAM

The table is read one row per token, so it does not need GPU memory. With `--embed-on-host`
(`vllm027/host_embedding.py`) the loader copies it to pinned host RAM right after vLLM has loaded the dense weights
and before the bank is sized, and makes the parameter's storage that host copy: it stays a CUDA tensor of the same
shape and dtype, so vLLM's compiled forward and its CUDA graphs read it with the same `F.embedding`, across PCIe.
Measured on this machine (inside `torch.compile` and a CUDA graph): one decode token's lookup 2.8 -> 6.0 µs, a
1,024-token prefill chunk 34 µs -> 1.31 ms, the rows bitwise equal (`tests/test_host_embedding.py`). The 620 extra
slots move experts from the CPU to the GPU. On the stress requests, one boot each: CPU experts per layer and token
2.83 -> 1.86, CPU timeouts 1,591 -> 729, thinking decode 30.7 -> 48.6 tokens/s with a 6k-token prompt and 27.3 ->
42.9 tokens/s after a 31k-token prompt. The output head (also 0.95 GiB) stays on the GPU: it is read in full every
token.

## 4. Verification

All on this machine (**measured**). Before the benchmark ran:

| gate | result |
|---|---|
| `tests/q4int/test_store.py` | round trip byte-exact; weights bit-equal to compressed-tensors (9 experts, two paths); 2,400 values; 3 experts × 40 layers read back from the built store |
| `tests/q4int/test_kernels.py` | decode T = 1, 2, 3, 8 (bank, host records, absent, dropped picks) and prefill T = 17 to 1,024 within 4.4e-3 of float64; CUDA-graph replay equal to eager |
| `tests/q4int/test_cpu_experts.py` | CPU kernel 1.8e-2, served protocol 1.25e-2 to 1.47e-2, GPU fallback ≤ 4.7e-3 |
| `tests/check_rescue_log.py` (2 boots) | think agreement 0.99975 and 0.99981 with the rule (pass ≥ 0.999); no illegal rescue |
| `tests/smoke_server.py --profile code-8gb-q4int` | all checks pass: refusals, serving, boot record, think selection at the budget with the reference's quota, refreshes |
| memory, 3 boots | 53.1, 53.1 and 63.1 MiB free at the peak |

After the backend descriptors and the request-lifecycle changes (the code of this page), with the 40 MiB margin:

| gate | result |
|---|---|
| `tests/test_backends.py` | all 38 checks pass (descriptors, schema validation, isolated discovery, interface, layout check, CPU offsets) |
| `tests/test_lifecycle.py` | all 26 checks pass |
| `tests/test_quota.py`, `tests/check_bundles.py` | pass |
| `tests/q4int/test_store.py`, `test_kernels.py`, `test_cpu_experts.py` | pass, with the same errors as before to the last digit |
| `tests/smoke_server.py --profile code-8gb-q4int` (value-by-value boot record, per-layer quota on every selection and refresh, HTTP 400 refusals, a request served after them) | pass |
| `tests/check_rescue_log.py` | think agreement 0.999914, answer 1.0; no illegal rescue |
| memory | 49.1, 51.1 and 53.1 MiB free at the peak over 3 boots |

With the embedding table in host RAM and 2,300 slots (the current profile):

| gate | result |
|---|---|
| `tests/test_host_embedding.py` | all 13 checks pass: the table's storage is the pinned host copy, lookups bitwise equal eager, under torch.compile and from a CUDA graph; tied tables refused |
| `tests/smoke_server.py --profile code-8gb-q4int`, 2 boots | pass, both |
| `tests/check_rescue_log.py` (stress boot) | think agreement 0.999785, answer 1.0; no illegal rescue |
| memory, 3 boots | 61.1, 71.1 and 71.1 MiB free at the peak |

With the CPU path's longer timeout (`timeout_us=4000,per_pair_us=500`, the current profile):

| gate | result |
|---|---|
| `tests/smoke_server.py --profile code-8gb-q4int` | pass |
| `tests/check_rescue_log.py` (stress boot) | think agreement 0.999854, answer 1.0; no illegal rescue |
| memory, 3 boots | 61.1, 71.1 and 73.1 MiB free at the peak |
| decode on the stress requests | 65.3 tokens/s thinking with a 6k-token prompt, 62.0 after a 31k-token prompt |

The NVFP4 code was moved into `backends/nvfp4` without arithmetic changes and checked on this machine against the
previous code: record layout, store bytes, engine state, every argument of the CUTLASS call, and the CPU-expert
module (CPU kernel, served protocol, GPU fallback) are bitwise equal. Its GPU gates
(`tests/nvfp4/test_cpu_experts.py`, `tests/smoke_server.py` on SM120) need an SM120 card and have not run on this
code yet.

## 5. LiveCodeBench v6: flip24 at budget 34%

The 24 problems of `runners/lcb/flip24.json` ([RESULTS.md](RESULTS.md#other-budgets-24-problems)), budget 3,482
(34%), seeds 42 and 1234, one fresh boot each, lighteval's task and Red Hat's sampling unchanged (seed 4158 was not
run with this profile; the FP8 profile below ran all three):

```bash
PROFILE=code-8gb-q4int bash runners/lcb/run_subset.sh 3482 42 <device>
```

The two runs, under `~/.apareto/results/lcb/` on the measuring machine. Both were started while the
profile was still called `code-8gb-int4` and keep that name in their tags; the rename changed names only, not one
line of arithmetic (backend, kernels, profile values are the same). Summarize them by naming the directories:

| seed | run directory |
|---|---|
| 42 | `lcb_flip24_code-8gb-int4_b3482_s42_20261129T005717Z` |
| 1234 | `lcb_flip24_code-8gb-int4_b3482_s1234_20261129T092006Z` |

```bash
~/.apareto/venv-lcb/bin/python runners/lcb/summarize_subset.py \
    ~/.apareto/results/lcb/lcb_flip24_code-8gb-int4_b3482_s{42,1234}_*
```

| seed | solved / 24 | trained (13) | held out (11) | router picks computed | rescued |
|---|---|---|---|---|---|
| 42 | 16 | 8 | 8 | 76.5% | 3.1% |
| 1234 | 13 | 8 | 5 | 77.0% | 3.1% |

The NVFP4 reference at the same budget on an RTX 5070 Ti: 14, 10 and 12 solved (12.0 ± 2.0), 75.4% of picks
computed; for the same seeds, 42 and 1234, it solved 14 and 10. Two seeds are two runs (**measured, 2 boots**,
14.5 ± 2.1).

Per seed 1234 (measured): 8 h 22 min; thinking decode 47.6 tokens/s median per request; no server error.
Per seed 42 (measured): 8 h 20 min for the 24 problems; 13 of them thought past 60,000 tokens; the longest request
decoded 62,634 tokens in 1,580 s (lighteval's timeout is 2,400 s); thinking decode 47.6 tokens/s median per request,
the answer phase 50.8 tokens/s; no server error.

### Decode speed on flip24 prompts: the CPU path's timeout, and parallel requests

Measured afterwards on this machine (**measured, one boot per row**): the first four flip24 problems, each prompt
exactly as lighteval sent it (taken from seed 42's details), Red Hat's sampling (temperature 1.0, top_p 0.95, top_k
20, presence penalty 1.5, seed 42), 2,000 generated tokens per problem, not scored. Speed and counters come from the
server's own records.

| setting | 4 problems, wall time incl. prefill | decode per request | CPU experts per layer and token | CPU timeouts (share of layer calls) |
|---|---|---|---|---|
| 1,680 slots, embedding on the GPU, default timeout (the seeds' setting) | — | 32.0 to 38.9 tokens/s (35.9 overall) | 2.40 | 1.07% |
| 2,300 slots, embedding in host RAM, default timeout | 162 s, 49.4 tokens/s | 51.6 to 60.0 tokens/s | 1.56 | 0.44% |
| the same, 2 requests at a time (2,270 slots) | 189 s, 42.2 tokens/s | 21.7 to 25.6 tokens/s | 1.63 per row | 1.55% |
| 2,300 slots, embedding in host RAM, `timeout_us=4000,per_pair_us=500` | 132 s, 60.8 tokens/s | 68.4 to 73.2 tokens/s (70.9 overall) | 1.55 | 0.02% |
| the same, 2 requests at a time (2,270 slots) | 108 s, 74.4 tokens/s | about 45 tokens/s | 1.59 per row | 0.02% |

**The timeout.** The CPU-expert setting's defaults (`timeout_us` 1,000 plus `per_pair_us` 150 per pair) let the GPU
give up on the CPU in about 0.5% of layer calls in the flip24 runs (seed 42: 267,208 timeouts, 834,367 expert pairs
recomputed; seed 1234: 257,465 and 800,076) and in about 1% of the first 2,000 tokens of a problem. Each one costs
the full wait and then a read of the pairs' weights over PCIe 3.0 x4, slower than waiting for the CPU, whose layer
call takes 93 µs for one expert and 1,077 µs for eight. With 4,000 µs plus 500 µs per pair the GPU waits for the
CPU in practically every call, and decode on these prompts runs at 70.9 tokens/s: about twice the seeds' setting,
from the embedding move and the timeout together. The profile now sets `timeout_us=4000,per_pair_us=500`; the
flip24 seeds 42 and 1234 ran with the defaults.

**Parallel requests.** With two requests decoding together, the keep-sets overlap strongly (§5, the A/B/C/D
measurement: another problem's keep-set contains 68.1% of picks against 70.6% for the problem's own), but the
experts picked per step do not: only about 4% of the CPU's (token, expert) pairs were shared between the two rows
(1.042 pairs per distinct expert), so the CPU's work per step almost doubles, as expected for two tokens per step.
With the default timeout the extra CPU time turned into timeouts and PCIe fallbacks, and a two-request step took
about 2.4 times as long as a one-request step: less throughput than one at a time. With the longer timeout two
requests give 74.4 tokens/s in total, 22% more than one at a time with the same timeout, at about 45 tokens/s per
request. Two parallel requests need about 40 MiB more GPU memory (more CUDA graphs and per-request buffers; 2,270
slots instead of 2,300) and the pause arena in host RAM (server peak 25.3 GB). On flip24, where about half the
requests think to around 60,000 tokens, two long requests exceed the shared 1.4 GB KV cache together, one is paused,
and the time it waits counts against lighteval's 2,400 s timeout per request. Measured on whole problems with the
FP8 KV cache below.

### FP8 KV cache, two requests at once: flip24, three seeds

Profile `code-8gb-q4int-fp8`: `code-8gb-q4int` with the full-attention KV cache in FP8 (`kv_cache_dtype fp8`, 66
blocks, 726 MB for 64k tokens; the DeltaNet state stays bf16), FlashInfer's workspace at 64 MiB instead of its
394 MiB default (vLLM picks FlashInfer for FP8 KV on sm_86), the freed memory as bank slots (2,626), and two
requests decoding at once in the shared KV cache (`max_num_seqs 2`). The three flip24 runs below were made with 65
blocks (720 MB) and 2,630 slots; with 65 blocks a request could not grow past 65,392 tokens, and in the first full
run two requests ended up paused at once and the host arena ran out:

```bash
PROFILE=code-8gb-q4int-fp8 bash runners/lcb/run_subset.sh 3482 42 <device>
```

Gates on the boot before the seeds (**measured, 1 boot**): server pass, NVML minimum free 67.1 MiB; rescue on a
2,898-token think, agreement 0.999819, 0 illegal rescues; smoke (refusals, quota, refreshes) pass. Before that,
retrieval at 58,000 tokens of context (six planted codes, two prompts): 6/6 and 6/6 with FP8, the same as bf16.

| seed | run directory | solved / 24 | trained (13) | held out (11) | router picks computed | wall time |
|---|---|---|---|---|---|---|
| 42 | `lcb_flip24_code-8gb-q4int-fp8_b3482_s42_20261129T233030Z` | 12 | 6 | 6 | 76.6% | 4 h 44 min |
| 1234 | `lcb_flip24_code-8gb-q4int-fp8_b3482_s1234_20261130T041458Z` | 15 | 7 | 8 | 76.5% | 4 h 39 min |
| 4158 | `lcb_flip24_code-8gb-q4int-fp8_b3482_s4158_20261130T085401Z` | 15 | 10 | 5 | 76.4% | 4 h 40 min |

**14.0 ± 1.7** solved (**measured, 3 boots**). The bf16 seeds above: 16 and 13 (14.5 ± 2.1, 2 boots); the NVFP4
reference: 12.0 ± 2.0. The spreads overlap; three seeds of 24 problems do not separate these. The bf16 seeds also
differ in more than the KV dtype (1,680 slots, embedding on the GPU, the default CPU timeout, one request at a
time), so no difference here can be put on FP8 alone.

Speed, from vLLM's 10-second throughput samples (**measured, 3 boots**; no server error in any run):

| seed | overall | two requests decoding | one request decoding | time with two | tokens generated | pauses |
|---|---|---|---|---|---|---|
| 42 | 82.9 tokens/s | 94.1 | 67.1 | 58% | 1.40 M | 23 |
| 1234 | 83.3 tokens/s | 94.1 | 67.3 | 59% | 1.38 M | 23 |
| 4158 | 82.5 tokens/s | 92.2 | 67.8 | 60% | 1.37 M | 21 |

A seed takes about 4 h 40 min against 8 h 20 min for the bf16 seeds. One request alone decodes at about 67
tokens/s, below the 78 measured at short context, because the requests are long (attention reads the whole KV cache
of ten layers per token). Two long requests fill the shared 64k cache together about once per problem: one is
paused with a median of about 20,600 tokens held (16,000 to 31,000), its KV copied to host RAM and back when space
frees (5.8 GB each way per seed). None of the 72 requests hit lighteval's timeout.

Side by side, flip24 at 34%. The bf16 speeds are computed from those runs' server logs the same way (one request
at a time, so no pauses). Both profiles generate about the same number of tokens per seed (1.36 to 1.40 M), so the
shorter wall time is decode speed, 1.81 times the bf16 profile's:

| run | solved / 24 | trained (13) | held out (11) | wall time | overall | two decoding | one decoding | pauses |
|---|---|---|---|---|---|---|---|---|
| FP8, seed 42 | 12 | 6 | 6 | 4 h 44 min | 82.9 tokens/s | 94.1 | 67.1 | 23 |
| FP8, seed 1234 | 15 | 7 | 8 | 4 h 39 min | 83.3 tokens/s | 94.1 | 67.3 | 23 |
| FP8, seed 4158 | 15 | 10 | 5 | 4 h 40 min | 82.5 tokens/s | 92.2 | 67.8 | 21 |
| **FP8, 3 seeds** (measured, 3 boots) | **14.0 ± 1.7** | 7.7 ± 2.1 | 6.3 ± 1.5 | 4 h 41 min | 82.9 tokens/s | 93.5 | 67.4 | 22.3 |
| bf16, seed 42 | 16 | 8 | 8 | 8 h 20 min | 45.6 tokens/s | — | 45.6 | 0 |
| bf16, seed 1234 | 13 | 8 | 5 | 8 h 22 min | 46.0 tokens/s | — | 46.0 | 0 |
| **bf16, 2 seeds** (measured, 2 boots) | **14.5 ± 2.1** | 8.0 ± 0.0 | 6.5 ± 2.1 | 8 h 21 min | 45.8 tokens/s | — | 45.8 | 0 |
| **NVFP4 on SM120, 3 seeds** ([RESULTS.md](RESULTS.md#other-budgets-24-problems)) | **12.0 ± 2.0** | 7.7 ± 3.1 | 4.3 ± 2.3 | about 3 h per run | not recorded | | | |

The NVFP4 runs were on an RTX 5070 Ti (seeds 42 / 1234 / 4158: 14 (11 / 3), 10 (7 / 3), 12 (5 / 7)); its wall time
is RESULTS.md's estimate for those runs, and their decode speed on this subset is not in the docs.

The five Q4INT runs' outcomes, counters and stored outputs are in [results/lcb_v6](../results/lcb_v6/README.md)
(`flip24_q4int_bf16kv_b3482_s<seed>`, `flip24_q4int_fp8kv_b3482_s<seed>`), re-scorable with `runners/lcb/rescore.sh`.

### Decode speed after the expert-kernel changes

The flip24 seeds above ran before two changes to the expert arithmetic. Each was measured as an A/B on the
`code-8gb-q4int-fp8` profile (**measured, 3 fresh boots per side, alternating**): flip24 prompts 0 and 1 side by
side, then 2 and 3 side by side, then prompt 0 alone, 2,000 tokens each (`min_tokens`), Red Hat's sampling, seed
42, contexts under 2,700 tokens. "Two decoding" is the mean of vLLM's 10-second throughput samples while both
requests decode; "alone" is the single request's own decode rate (`decode_phases`).

| change | two decoding, before -> after (per boot) | alone, before -> after (per boot) |
|---|---|---|
| GPU expert kernel without the host table where no absent expert reaches it (`BANK_ONLY_DECODE`, `BankEngine.decide_gpu_host`) | 101.0 / 101.2 / 100.2 -> 108.9 / 108.0 / 108.3 tokens/s, **+7.5%** | 76.9 / 76.8 / 76.7 -> 82.4 / 82.3 / 82.2, **+7.2%** |
| CPU kernel: eight rows reduced before scaling, next group prefetched | 108.3 / 104.8 / 104.8 -> 118.9 / 118.7 / 119.0 tokens/s, **+12.2%** | 82.1 / 81.8 / 81.9 -> 88.5 / 88.8 / 88.7, **+8.3%** |

CPU timeouts stayed at 0.008 to 0.012% of layer calls in all twelve boots. The first change removes a cost of the
q4int GPU kernels: with a host table they compile a variant that reads every expert with narrow loads (gate/up 69 µs
instead of 27 µs per layer, down 31 instead of 12; `nsys`, 200 calls each). The second makes the CPU path faster:
per expert on one thread 173 -> 125 µs, through the 3-core pool 8 to 12% per layer call; in serving the gain was
larger than that predicted (+3 to 4%), for reasons not yet examined. Both A/Bs ran at short context; a whole flip24
run with both changes has not been made, so the wall times and scores above are those of the code before them.

### An indicator for the transfer: router picks inside the keep-set (A/B/C/D)

Coverage, the share of the router's picks that a keep-set contains, is an indicator and not a test: which experts
a request needs is only known from the benchmark score (the flip24 and full runs above).

Measured before the serving work, with a separate probe on this checkpoint (stock transformers modules, experts
dequantized exactly as compressed-tensors does; not this repository's server): 10 LiveCodeBench v6 problems in the
benchmark's prompt format, 5 trained (3832, 3793, abc395_a, abc388_c, abc393_d) and 5 held out (3811, 3795,
abc392_a, abc396_c, arc194_c); R\* features from one read forward over prompt and spacer; then 1,000 generated
tokens per problem with **every expert available** (no keep-set), recording each token's 8 router picks and weights
in all 40 layers. Recomputed from those raw records with `scripts/rstar_emit.py` and the shipped think bundle
(**measured**, one run per problem). Per budget, the share of all (token, layer, pick) picks, and of their routing
weight, that lies inside:

- **A** the keep-set R\* predicts from the problem's own features;
- **B** the prompt-independent keep-set (the bundle's prior, cut to the budget);
- **C** the keep-set predicted for another problem (the next in the list above);
- **D** the upper bound: per layer, the quota's number of experts this request picked most often.

| budget | A picks / weight | B | C | D |
|---|---|---|---|---|
| 29% (2,970) | 64.7 / 69.0 | 64.1 / 68.6 | 62.3 / 66.7 | 80.4 / 83.0 |
| 34% (3,482) | 70.6 / 74.6 | 69.7 / 74.1 | 68.1 / 72.2 | 84.7 / 87.0 |
| 42% (4,301) | 78.1 / 81.4 | 77.3 / 81.1 | 75.9 / 79.5 | 89.9 / 91.6 |
| 49% (5,018) | 83.5 / 86.1 | 82.5 / 85.6 | 81.5 / 84.4 | 93.2 / 94.4 |
| 56% (5,734) | 87.7 / 89.7 | 86.9 / 89.4 | 85.9 / 88.2 | 95.6 / 96.5 |
| 63% (6,451) | 91.2 / 92.6 | 90.4 / 92.3 | 89.7 / 91.4 | 97.3 / 97.9 |

Split, at 34%: trained A 71.4 / 75.5, B 70.0 / 74.4, C 68.2 / 72.6, D 85.1 / 87.5; held out A 69.7 / 73.7,
B 69.4 / 73.7, C 67.9 / 71.9, D 84.3 / 86.5. The other budgets show the same pattern.

What the numbers are: A is above B and C at every budget, by about 1 point over B (0.3 on the held-out problems)
and 2 to 2.5 over C; D is 14 to 6 points higher. The same measurement on the NVFP4
checkpoint ([RESULTS.md](RESULTS.md#how-much-of-the-keep-set-is-prediction), made through this repository's
server) gives the same pattern: at 34%, A 72.8, B 71.6, C 70.9, D 85.6 for picks. As far as this indicator goes, the
predictor behaves on this checkpoint as it does on the one it was made for; the test of the transfer is the
benchmark score. Two differences from the served runs: here nothing is refreshed during the 1,000 tokens and
nothing is rescued, while the flip24 runs refresh every 1,056 thinking tokens and rescue about 3% of the picks (76.5%
of picks computed at 34%, seed 42).

## 6. Differences from the reference, and what they mean

| | here | reference |
|---|---|---|
| checkpoint | Q4INT W4A16 | NVFP4 |
| keep-set on the GPU | 1,680 of 3,482 in the flip24 seeds 42 and 1234 (2,300 in the current profile, with the embedding table in host RAM); the rest and most rescues on the CPU | all (5,256 slots) |
| arithmetic | GPU bf16 activations, CPU int8 | GPU FP4 activations, CPU int8 for rescues |
| requests at once | 1 | up to 3 |
| GPU margin | 40 MiB | 200 MiB |

Budget, quota, R\* bundles, rescue rule, midrun, ladder, context, sampling and scoring are the same; the bundles
are byte for byte those of the NVFP4 runs (`tests/check_bundles.py`). A difference in
problems solved can therefore come from the checkpoint as well as from the run-to-run spread, which on these 24
problems is larger than any budget effect measured on SM120 (RESULTS.md).

## 7. Limits and next steps

- One machine, one card. The bank size depends on the driver and what else holds the GPU; find it by booting
  (§3).
- Prefill streams every layer's experts from host RAM over PCIe; on a x4 Gen3 link a 1,024-token chunk takes a few
  seconds. Small next to minutes of decode on this benchmark.
- A third of the keep-set (half with the table on the GPU) runs on the CPU here, so the CPU kernel, its core count and
  the CPU path's timeout set the decode speed (§5).
- Not done yet: the bf16 profile's third flip24 seed (4158); the NVFP4 GPU gates on SM120 after the backend move.
