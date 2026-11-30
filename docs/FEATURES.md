# Extra features

The method of this project is the prediction of a request's experts and the decode on them: R\*, the keep-set,
the rescue rule, the refreshes and the memory tiers ([HOW-IT-WORKS.md](HOW-IT-WORKS.md)). This page is about what
was built around it: features that are not part of the method, that the method does not need in principle, and
that the benchmark could not have been served or checked without.

| feature | what it is for | in the benchmarked configuration | switch |
|---|---|---|---|
| [Nudging](#1-nudging) | makes a request that thinks in circles finish | yes | `--ladder off` |
| [KV-cache offloading](#2-kv-cache-offloading-pause-and-resume) | lets long requests share one KV cache | yes | none with one request at a time |
| [Verification and measurement](#3-verification-and-measurement) | routing log, audit hooks, profiling switches | no, off by default | per option |
| [Benchmark tools and data](#4-benchmark-tools-and-data) | subset runs, re-scoring, published run data | not applicable | scripts |
| [Platform support](#5-platform-support) | cards with 12 and 8 GB, and GPUs before the 50 series | no | `--profile`; the weight format is read from the checkpoint |

Nudging and KV-cache offloading were on in every published LiveCodeBench run, and neither has been measured
switched off in this release ([LIMITS.md](LIMITS.md)).

## 1. Nudging

**What.** A request may generate 64,000 tokens, reasoning and answer together. One that is still reasoning at the
cap returns no answer and is scored as failed. Nudging writes text into the reasoning to move it on: a short
phrase when the reasoning repeats itself (from 40,000 tokens), and at 60,000 tokens `</think>` itself, so the
answer can start.

**Why it is separate from the method.** It reads and writes output tokens only. It does not read or change a
keep-set, and it would work the same on the dense model.

**Why it is there.** On this benchmark about a quarter of the requests reason until the hard nudge at 60,000
tokens (43, 39 and 51 of 175 in the three published runs). Without it those requests would end without an answer.

**What to know.**
- The schedule is `config/ladder.json`; a client cannot replace it.
- It is a deviation from the benchmark recipe, and the dense baseline ran without it.
- A hard nudge gives a request the chance to answer; it does not make a looping request solve its problem.

Full description: [HOW-IT-WORKS.md §5](HOW-IT-WORKS.md#5-nudging). What it did in the runs:
[RESULTS.md](RESULTS.md#what-the-nudging-did). Code: `apareto_loader/ladder.py`, `vllm027/ladder.py`.

## 2. KV-cache offloading (pause and resume)

**What.** The requests decoding together share one KV cache, sized for about one full-length request. When it is
full, one request is paused: its attention KV and recurrent state are copied to pinned host RAM, its blocks are
freed, and when there is room again the bytes are copied back and the request continues from the same token.

**Why it is separate from the method.** It is memory management for the KV cache, not for the experts.

**Why it is there.** Stock vLLM handles a full cache by preempting a request: it discards the state and computes
the whole context again. Here that would be wrong as well as slow, because the request's state was built under
keep-sets that changed along the way, and a recomputation would run under one. So the state is kept.

**What to know.**
- 186 to 197 pauses per benchmark run, every one resumed; 123 to 129 of the 175 requests are paused at least once.
- A pinned host arena of 2.74 GiB holds the state of up to two paused requests.
- The cost is waiting, not copying: with the benchmark's long reasoning the server decodes about two requests
  at a time, not three.
- With `--max-num-seqs 1` nothing is paused and there is no arena.

Full description: [HOW-IT-WORKS.md §6](HOW-IT-WORKS.md#pause-and-resume). Figures:
[RESULTS.md](RESULTS.md#what-pausing-did), [MEMORY.md](MEMORY.md#host-ram). Code: `vllm027/concurrent_pause.py`,
`vllm027/kv_offload.py`.

## 3. Verification and measurement

All of these are off in a served configuration.

- **Routing log** (`--routing-log`): records, for every generated token and layer, the router's picks and what
  happened to each (kept, rescued, dropped). `tests/check_rescue_log.py` recomputes the rescue rule from it.
  Decode is about ten times slower with it.
- **Audited runs** (`--audit`, `--worker-cls`, `--scheduler-cls`): the server accepts an audited worker and
  scheduler from outside the tree, which check every dispatched expert against the keep-set. The release ships
  none ([RUNNING.md](RUNNING.md#verification-runs)).
- **Measurement switches:** environment variables for step timing, kernel profiles and memory statistics
  ([RUNNING.md](RUNNING.md#measurement-switches)).
- **Run statistics:** `scripts/server_stats.py` summarises a run's records: pick shares, rescues, pauses, memory
  peaks.

## 4. Benchmark tools and data

- **The runner** (`runners/lcb/`): Red Hat's lighteval recipe for LiveCodeBench v6 against the server, one seed
  per boot, several GPUs ([RUNNING.md](RUNNING.md#livecodebench-v6)).
- **Subset runs** (`run_subset.sh`, `budget_study.sh`): a list of problems at any budget
  ([FLIP24.md](FLIP24.md) on the 24-problem list used for the budget study).
- **Re-scoring** (`runners/lcb/rescore.sh`): scores a published run's outputs again with lighteval, without a GPU.
- **Run data** ([results/lcb_v6](../results/lcb_v6)): every benchmark run's outcome per problem, its counters and
  the model's outputs.
- **Coverage data and script** ([results/coverage_nvfp4](../results/coverage_nvfp4),
  `scripts/keepset_coverage.py`): recorded router picks, and how much of them a keep-set contains.

## 5. Platform support

The published results are measured on one platform: a 16 GB RTX 50-series card (SM120) with an NVFP4 checkpoint
and the `code` profile. Two things extend the server beyond it.

| | benchmarked | also supported |
|---|---|---|
| GPU memory | 16 GB | 12 GB and 8 GB |
| GPU generation | RTX 50 series (SM120) | compute capability 8.0 and newer (RTX 30 and 40 series) |
| expert weight format | NVFP4 | 4-bit integer ("Q4INT") |

**Smaller cards: profiles.** `config/profiles.json` holds, next to `code`, a faster 16 GB profile and profiles
for 12 GB and 8 GB. A profile sets the expert slots on the GPU, the KV cache, the context length and the number
of requests at once. The 12 and 8 GB NVFP4 profiles are measured for memory and speed on a simulated card, one
request at a time ([RUNNING.md](RUNNING.md#cards-with-16-12-and-8-gb), [MEMORY.md](MEMORY.md)).

**Older GPUs: a second weight format.** NVFP4 needs an RTX 50-series GPU. A second backend computes 4-bit
integer experts on older cards. Everything that depends on the weight format and on the GPU sits behind one
interface (`apareto_loader/backends/`); the backend is chosen at boot from the checkpoint's expert tensors. It is
measured on one 8 GB card for memory, speed and the 24-problem subset
([Q4INT-RUNNING.md](Q4INT-RUNNING.md)).

**What is not measured.** The benchmark score on all 175 problems exists for the benchmarked platform only. The
prediction was made for the NVFP4 checkpoint and is used unchanged with the other format.
