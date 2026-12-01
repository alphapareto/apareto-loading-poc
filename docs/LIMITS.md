# Limits of this proof of concept

## Scope

- **The benchmark does not isolate the prediction.** It shows that the model keeps its score on the keep-set.
  A keep-set that is the same for every prompt covers nearly as many of the router's picks, and on held-out
  problems the per-request prediction covers no more than it
  ([RESULTS.md](RESULTS.md#how-much-of-the-keep-set-is-prediction)). Whether the prediction pays off needs a
  workload that one fixed set of experts cannot serve, which is not measured here.
- **One benchmark.** This release serves and measures LiveCodeBench v6 (the `code` profile). Agentic serving
  (multi-turn tool use) is not part of it.
- **Thinking requests only.** Every request is served with thinking on, as LiveCodeBench runs. A request rendered
  with thinking off, one sent with `select=false`, one at another budget than the server's, and one too long for
  the read are refused with an error; the server keeps serving.
- **One model geometry.** Qwen3.6-35B-A3B: 40 MoE layers × 256 experts. The R\* bundles index (layer, expert)
  seats, so another MoE model needs its own bundles. Other quantizations of this model with the same geometry
  can be served, but only the RedHatAI NVFP4 checkpoint is tested.
- **Two expert backends, one of them benchmarked.** The NVFP4 backend runs on SM120 (RTX 50-series) only, and
  every result in [RESULTS.md](RESULTS.md) is measured with it. The Q4INT backend runs on compute capability 8.0
  and newer; it is implemented and gated on one 8 GB sm_86 card ([Q4INT-RUNNING.md](Q4INT-RUNNING.md)), and no
  other card or checkpoint has been tried. A checkpoint whose expert tensors are not exactly one backend's names,
  dtypes and shapes is refused. TP=1 and PP=1: one GPU per server.
- **Text only.** The server runs with `--language-model-only`; the vision tower is not loaded.
- **Linux x86-64**, with AVX2 for the CPU-served experts, and at least 3 cores per server (2 are reserved for the
  rescue).

## Serving

- **Up to three requests decode at once per server** (`max_num_seqs`); further requests queue. Throughput beyond
  that comes from more servers (one per GPU).
- **Prefix caching is off.** R\* reads features captured during prefill, and a cached prefix would skip that
  prefill.
- **No speculative decoding.** The model's MTP head is not served; the server refuses a speculative config. All
  published speeds are therefore without MTP.
- **Not tuned for speed.** The release shows that the prediction works. Placement of experts between GPU memory,
  host RAM and the CPU is the simplest that follows from the prediction.
- **Single-turn requests.** Each request is prefilled from its first token; a conversation's earlier turns are
  not reused.
- **Host RAM.** The rescue needs the whole expert store pinned in host RAM (17 GiB) plus room for paused
  requests' KV. The launcher checks for 25 GiB free at boot; the server peaks at up to 26.6 GiB, so have 27 GiB free ([MEMORY.md](MEMORY.md)).
- **Long prompts cost more to prefill.** Each prefill chunk streams the experts missing from the bank over PCIe.

## Quality

- **Decode is restricted to the keep-set, plus the rescue.** Router picks outside the keep-set are dropped,
  except the at most one per token and layer the rescue rule restores. That is the trade the method makes, and
  it is why the results compare against the dense model under the same harness ([RESULTS.md](RESULTS.md)).
- **Nudging is part of the measured configuration.** The quality claim is for masked decode with nudging
  ([HOW-IT-WORKS.md §5](HOW-IT-WORKS.md#5-nudging)); without it, it is not measured here. A hard nudge ends the reasoning but
  not always the rambling: in about half of those requests the answer runs into the token cap.
- **R\* bundles are fixed data.** They are not adapted per deployment, and this repository has no tooling to
  produce them.
- **Part of the benchmark is training data.** 70 of LiveCodeBench v6's 175 problems were part of R\*'s training
  data; the other 105 were held out, on purpose. [RESULTS.md](RESULTS.md) reports the two groups separately.
- **Three budgets are measured on the whole benchmark.** The budget is a free parameter, and the per-layer quota
  is interpolated between the budgets the bundles list. The default (5,018, 49%), 3,482 (34%) and 2,458 (24%) have a result
  on all 175 problems ([34%](RESULTS.md#a-lower-budget-on-all-175-problems-34),
  [24%](RESULTS.md#a-quarter-of-the-experts-on-all-175-problems-24)); thirteen budgets from 4% to
  63% were run on a 24-problem subset only ([RESULTS.md](RESULTS.md#other-budgets-24-problems)). The memory and
  speed figures are for the default budget.

## Not in this release

- **Verification serving:** the audited worker and scheduler that check every dispatched expert against the
  keep-set are not included. `scripts/serve_bank.py` accepts them from outside the tree (`--audit`,
  `--worker-cls`, `--scheduler-cls`; [RUNNING.md](RUNNING.md#verification-runs)). Production serving keeps its own
  checks, and `--routing-log` with `tests/check_rescue_log.py` checks the rescue rule offline
  ([HOW-IT-WORKS.md §8](HOW-IT-WORKS.md#8-what-is-checked-and-when)).
