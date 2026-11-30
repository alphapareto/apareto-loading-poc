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
| `flip24_b<budget>_s<seed>` | the 24 problems of [runners/lcb/flip24.json](../../runners/lcb/flip24.json) at thirteen budgets from 410 (4%) to 6,451 (63%); 410 and 614 with seed 42 only |

Seeds are 42, 1234 and 4158. Every run is one server boot, or one per GPU when a run used two; `runs.json` has the
number. The research code is the code base the method was developed in
([RESULTS.md](../../docs/RESULTS.md#livecodebench-v6)); its runs are listed for their outcomes, and their outputs are
not part of this repository.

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
