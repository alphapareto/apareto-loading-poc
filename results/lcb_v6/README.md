# LiveCodeBench v6: run data

The data behind the benchmark tables of [docs/RESULTS.md](../../docs/RESULTS.md): which problems each run solved,
what the model wrote, and the counters of each run. With it the scores can be recomputed, and the model's outputs
re-scored with lighteval, without a GPU.

| file | what it holds |
|---|---|
| `outcomes.csv` | one row per problem, one column per run: 1 solved, 0 not, empty when the run did not include the problem. `group` is `trained` or `held_out` ([runners/lcb/trained_problems.json](../../runners/lcb/trained_problems.json)); `flip24` marks the 24 problems of the budget study |
| `runs.json` | one entry per run: budget, seed, problem set, problems solved (and split), and for the runs of this release the generated tokens, the share of router picks outside the keep-set, rescued and dropped, hard nudges, cut-offs at the cap, memory peaks and pauses |
| `generations/<run>.parquet` | for the runs of this release: the model's reasoning and answer for every problem, as lighteval stored them. The prompts are removed; lighteval builds them from the dataset |

## The runs

| name | what |
|---|---|
| `research_dense_s<seed>` | all experts, research code, no nudging. Outcomes only |
| `research_b5018_s<seed>` | budget 5,018 (49%), research code. Outcomes only |
| `b5018_s<seed>` | budget 5,018 (49%), this release, all 175 problems |
| `b3482_s<seed>` | budget 3,482 (34%), this release, all 175 problems |
| `b2458_s<seed>` | budget 2,458 (24%), this release, all 175 problems |
| `flip24_b<budget>_s<seed>` | the 24 problems of [runners/lcb/flip24.json](../../runners/lcb/flip24.json) at thirteen budgets from 410 (4%) to 6,451 (63%); 410 and 614 with seed 42 only |
| `flip24_q4int_bf16kv_b3482_s<seed>` | the 24 problems at 3,482 (34%) with the Q4INT checkpoint on an RTX 3070 Ti (8 GB), 16-bit KV cache, one request at a time; seeds 42 and 1234 |
| `flip24_q4int_fp8kv_b3482_s<seed>` | the same with the FP8 KV cache and two requests at once (profile `code-8gb-q4int-fp8`); seeds 42, 1234 and 4158 |
| `q4int_fp8kv_b3482_s42` | all 175 problems at 3,482 (34%) with the Q4INT checkpoint on the RTX 3070 Ti, profile `code-8gb-q4int-fp8`; seed 42 |

Unless the name says `q4int`, a run used the NVFP4 checkpoint on an RTX 5070 Ti (SM120). Seeds are 42, 1234 and
4158. Every run is one server boot, or one per GPU when a run used two; `runs.json` has the
number. The research code is the code base the method was developed in
([RESULTS.md](../../docs/RESULTS.md#livecodebench-v6)); its runs are listed for their outcomes, and their outputs are
not part of this repository.

## The Q4INT runs on the RTX 3070 Ti

The five `flip24_q4int_*` runs and the full run `q4int_fp8kv_b3482_s42`
([docs/Q4INT-RUNNING.md](../../docs/Q4INT-RUNNING.md) §5) carry what distinguishes them in `runs.json`: `backend`,
`gpu` (and the host it ran on), `profile`, `kv_cache_dtype`, `max_num_seqs` and `bank_slots`.
The two bf16 runs were made while the profile was called `code-8gb-int4`, with 1,680 bank slots,
the token-embedding table on the GPU and the CPU path's default timeout; the profile has changed since
(`code-8gb-q4int` in config/profiles.json). All five ran before the two expert-kernel changes measured in
Q4INT-RUNNING.md §5; no run recorded the commit it was served from.

`q4int_fp8kv_b3482_s42` ran after both expert-kernel changes, with the KV pool sized for one request at
`max_model_len`: 66 blocks (62 for attention, 3 GDN state blocks and vLLM's null block) and 2,626 bank slots, one
block more and four slots fewer than the five `flip24_q4int_fp8kv_*` runs had. With 65 blocks, two requests that
together outgrew the pool could both be paused, and the host arena, sized for one paused request, ran out; the
server stopped with "Host arena exhausted". The run took 18 h 45 min on one boot (measured); 78 pauses, every one
resumed.

Their counters come from the servers' own records (`selections.jsonl`, `ladder.jsonl`, the memory samples), the
boot's warm-up request left out: the first request of each boot, before lighteval started, with the launcher's
8-token completion. In the two-request runs its counters sit in the first decode-epoch record, which is dropped with
it. Tokens are the server's decode counts per request, reasoning and answer; a request cut off at the cap is one
that decoded the maximum, 63,999 tokens after the first.

What these runs do not have:
- **`cpu_rescues_taken_over_by_gpu`.** On the 3070 the CPU computes keep-set experts outside the bank as well as
  rescues (`absent=cpu`), and its counters do not tell the two apart after a timeout. The runs give instead
  `cpu_pairs`, every (token, expert) pair the CPU was asked for, and `cpu_pairs_taken_over_by_gpu`, those the GPU
  computed after a timeout, rescues and keep-set experts together.
- **`rescues_on_gpu` in the bf16 runs** is 0.0, a measured value, not a missing one: the counters of both runs
  record no rescue computed on the GPU.

Re-scored with `runners/lcb/rescore.sh` (measured, one scoring each): `flip24_q4int_fp8kv_b3482_s42` 12 of 24 and
`flip24_q4int_bf16kv_b3482_s42` 16 of 24, the same as the original runs; `q4int_fp8kv_b3482_s42` 130 of 175, the
same problems solved as in the original run.

## Recomputing a score

```bash
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open('results/lcb_v6/outcomes.csv')))
for run in ('research_dense_s42', 'b5018_s42', 'b3482_s42'):
    done = [r for r in rows if r[run] != '']
    print(run, sum(int(r[run]) for r in done), 'of', len(done),
          '| held out', sum(int(r[run]) for r in done if r['group'] == 'held_out'))
PY
```

## Re-scoring a run with lighteval

```bash
bash runners/lcb/install.sh                                               # the harness, once
bash runners/lcb/rescore.sh results/lcb_v6/generations/b3482_s42.parquet
```

lighteval takes the stored outputs in place of generating, downloads LiveCodeBench's tests and scores them as in the
original run; it prints the pass rate and writes its details to a new directory. A full run takes a few minutes on
a desktop CPU.

- **The score can differ by one problem.** LiveCodeBench runs each answer against a time limit, and an answer close
  to it can pass in one scoring and fail in the next. Measured here: one run scored three times from identical
  outputs gave 133, 134 and 133 of 175, the same problem flipping.
- **What is checked.** The script points lighteval at a closed port, so a problem missing from the file fails the
  run instead of being generated.
- **What is not in the files.** The problem statements and tests are LiveCodeBench's and come from its dataset. The
  servers' logs and per-request records stay on the measuring machine; the counters taken from them are in
  `runs.json`.
