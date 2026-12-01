# The 24-problem subset: why these problems, and what they can and cannot show

[RESULTS.md](RESULTS.md#other-budgets-24-problems) reports thirteen budgets on 24 of the 175 LiveCodeBench v6
problems ([runners/lcb/flip24.json](../runners/lcb/flip24.json)). This page gives the reason for the choice and
checks it against the 12 runs of the whole benchmark whose outcomes are in
[results/lcb_v6/outcomes.csv](../results/lcb_v6/outcomes.csv). Every figure below is **computed** from that file
unless marked otherwise; the snippet at the end reproduces them.

## The short answer

- A run of all 175 problems takes about 7 hours on two GPUs, the 24 problems about 3 hours on one. Nine budgets
  with three seeds are 27 runs: about 40 hours on two GPUs for the subset, about 190 for the whole benchmark.
- In 12 full runs, 114 of the 175 problems had the same outcome every time. A change in the benchmark score can
  only come from the others, and the 24 are the most variable of them: 14% of the problems, 54% of the
  run-to-run variance.
- The subset is therefore a **sensitive indicator of change**, not an estimate of the benchmark score. Its solve
  rate is about 50%, the benchmark's about 74%.
- It cannot see a budget that starts to break the problems the model normally solves. That needs the whole
  benchmark, which has been run at 49%, 34% and 24% only.

## How the 24 were chosen

Before any of the budget runs, from research-code runs at budget 5,018 (49%): the problems whose outcome differed
most from run to run. The selection used no run of this release and no run at another budget. Not all of the
selection runs are in this repository, so the selection itself cannot be recomputed here; what can be checked is
how the 24 behave in runs that played no part in it (below).

13 of the 24 are problems the predictor was trained with and 11 are held out
([trained_problems.json](../runners/lcb/trained_problems.json)); the whole benchmark has 70 and 105.

## Where the benchmark's variation is

The 12 full runs: three seeds each of the dense model (research code), 49% (research code), 49% (this release)
and 34% (this release).

| problems | how many | hard / medium / easy | trained |
|---|---|---|---|
| solved in all 12 runs | 93 | 16 / 34 / 43 | 43 |
| solved in none | 21 | 18 / 3 / 0 | 2 |
| mixed, in the subset | 24 | 19 / 5 / 0 | 13 |
| mixed, not in the subset | 37 | 27 / 10 / 0 | 12 |

Difficulty is LiveCodeBench's own label (**measured** from its dataset).

![The 175 problems by the number of the 12 full runs that solved them; the 24 of the subset are all between 2 and 9](img/flip24_histogram.png)

- **Two thirds of the benchmark does not move.** 114 problems had one outcome in all 12 runs, across two code
  bases, three configurations and three seeds.
- **Every one of the 24 is mixed,** solved in 2 to 9 of the 12 runs. None of them is among the always-solved or
  never-solved problems.
- **The 24 carry more variance than the other 151 together.** Taking each problem's solve frequency `p` over the
  12 runs, the sum of `p(1 − p)` is 5.19 for the 24 and 4.35 for the 151: 54% of the total.

## Does the choice hold in runs that did not select them?

The six runs of this release and the three dense runs took no part in the selection.

| runs | of the 24, mixed | of the other 151, mixed | share of the variance in the 24 | solve rate, the 24 | solve rate, the 151 |
|---|---|---|---|---|---|
| 49%, research code (3) | 20 | 18 | 53% | 0.57 | 0.77 |
| 49% and 34%, this release (6) | 23 | 24 | 56% | 0.49 | 0.77 |
| dense, research code (3) | 17 | 17 | 50% | 0.54 | 0.77 |

- **The instability is a property of the problems, not of the runs that picked them.** In the six release runs
  23 of the 24 are still mixed, and of the 24 most variable problems in those runs 18 are in the subset.
- **It is not caused by masking.** The dense model solves 15, 12 and 12 of the 24 on its three seeds.
- **The same seed does not repeat an outcome.** A subset run and the full run at the same budget and seed agree
  on 33% to 67% of the 24 problems. Requests share the GPU in a different order, so the sampled text differs.

## How the subset relates to the benchmark score

| | all 175 | the 24 | the other 151 |
|---|---|---|---|
| dense, research code | 129.7 | 13.0 | 116.7 |
| 49%, research code | 130.3 | 13.7 | 116.7 |
| 49%, this release | 127.3 | 11.3 | 116.0 |
| 34%, this release | 128.7 | 12.0 | 116.7 |

Means over three seeds. Over the 12 single runs the other 151 problems give 116.5 ± 2.1 solved (113 to 119), the
24 give 12.5 ± 2.3 (9 to 16).

- **The differences between the four configurations are almost entirely in the 24.** The other 151 are at 116.0
  to 116.7 in all four.
- **So, where the 151 hold, the benchmark score is about 116.5 plus the subset's score,** with an error of about
  2 problems per run. That is the sense in which the subset indicates the 175-problem result.
- **The subset does not predict the 151.** Over the 12 runs the correlation between the two parts is 0.28: a run
  that does well on the 24 is not a run that does well on the rest.

## What the subset cannot show

- **A loss among the stable problems.** 93 problems were solved in every run. If a low budget made some of them
  fail, the subset would not register it, and the benchmark score would fall. The "116.5 plus" reading above is
  **measured** at 49% and 34%, and at 24% within its error (114.3 for the 151; see below), and **assumed** at
  every other budget.
- **Small effects.** One run of the 24 has a standard deviation of about 2.3 problems. The mean of three seeds
  has a standard error of 1.3, so two budgets must differ by about 4 problems of 24 (16 points of the subset's
  solve rate) before the difference stands out. The nine budget means from 16% to 63% lie within 4 of each other. The
  subset did register the fall below 16%: 12% and 8% solve 6.0 of 24 against 11.0 at 16%, and 4% solves 2.
- **The other mixed problems.** 37 more problems vary between runs and are not in the subset.
- **Anything about easy problems.** The subset has none; 19 of its 24 are labelled hard.
- **The prediction, at low budgets.** Below about 34% most of the keep-set is the same for every prompt
  ([RESULTS.md](RESULTS.md#how-much-of-the-keep-set-is-prediction)).

## What would settle a low budget

One run of all 175 problems at that budget, compared with the 114 stable problems above: any of the 93
always-solved problems failing is a signal the subset cannot give. Three seeds give the score with the same
spread as the published 49% and 34% results.

## The check at 24%

That run exists for one budget below the 12 runs used on this page: 24%, three seeds, in this release
(**measured**; [RESULTS.md](RESULTS.md#a-quarter-of-the-experts-on-all-175-problems-24)). The tables and the figure
above are still computed from the 12 runs at 49%, 34% and dense.

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| all 175 | 133 | 124 | 128 | 128.3 |
| the 24 | 17 | 11 | 14 | 14.0 |
| the other 151 | 116 | 113 | 114 | 114.3 |
| of the 93 always-solved, failed | 1 | 4 | 2 | |
| of the 21 never-solved, solved | 0 | 0 | 0 | |

- **The subset read the score correctly.** On the 24 problems alone, 24% looked level with the budgets above it
  (13.7 of 24 in the subset runs), and the benchmark score is level: 128.3 against 128.7 at 34%.
- **The other 151 moved down by about two problems,** from 116.0 to 116.7 in the earlier configurations to
  114.3, still inside the 113 to 119 of single runs. This is the part the subset cannot see, and it is small.
- **Seven always-solved problems failed in the three runs.** Four of those are correct programs that the harness
  cannot run, three are the model's own failures, one per seed. The 93 were chosen as "never failed in 12 runs",
  so a new run can only lose there.

## Reproducing the figures

```bash
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open('results/lcb_v6/outcomes.csv')))
full = [c for c in rows[0] if c.startswith(('research_dense', 'research_b5018', 'b5018_s', 'b3482_s'))]
solved = {r['question_id']: sum(int(r[c]) for c in full) for r in rows}
subset = {r['question_id'] for r in rows if r['flip24'] == '1'}
print('always', sum(n == 12 for n in solved.values()), 'never', sum(n == 0 for n in solved.values()),
      'mixed in the subset', sum(0 < solved[q] < 12 for q in subset),
      'mixed outside', sum(0 < n < 12 for q, n in solved.items() if q not in subset))
var = {q: n / 12 * (1 - n / 12) for q, n in solved.items()}
print('variance share of the subset', round(sum(var[q] for q in subset) / sum(var.values()), 2))
for c in full:
    print(c, 'subset', sum(int(r[c]) for r in rows if r['flip24'] == '1'),
          'other 151', sum(int(r[c]) for r in rows if r['flip24'] != '1'))
PY
```
