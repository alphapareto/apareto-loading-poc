# Results

Every figure is labeled **measured** (with its number of boots), **predicted** (from a formula) or **assumed**
(not yet checked).

This release is a proof of concept for one claim, at the `code` profile's defaults:

> **The model can generate on a keep-set of its experts chosen per request before decoding, and keep its score.**
> Decoding on the 49% of the experts that R\* ranks highest for the request, with nudging, scores within
> seed-to-seed spread of the dense model on LiveCodeBench v6, both on problems the predictor was trained on and on
> held-out problems.

The benchmark does not isolate what the per-request prediction contributes to that; a keep-set that is the same
for every prompt covers nearly as many of the router's picks
([How much of the keep-set is prediction](#how-much-of-the-keep-set-is-prediction)).

The masked side runs with nudging ([HOW-IT-WORKS.md §5](HOW-IT-WORKS.md#5-nudging)); the dense
side is the unmasked model without it. The claim is made at the profile's defaults. Two other budgets, 34% and 24%, are
measured on the whole benchmark as well ([34%](#a-lower-budget-on-all-175-problems-34),
[24%](#a-quarter-of-the-experts-on-all-175-problems-24)); any other setting is your own measurement.

## How the numbers are produced

- **Figures:** `python3 scripts/plot_results.py` draws every graph of the documentation from the data in
  `results/` (it needs matplotlib, which nothing else here does).
- **Run data:** [results/lcb_v6](../results/lcb_v6) has every benchmark run's outcome per problem, its counters,
  and for this release's runs the model's outputs, which `runners/lcb/rescore.sh` scores again with lighteval.
- **Quality:** LiveCodeBench v6 pass@1 over its 175 problems, one fresh server boot per seed, seeds 42, 1234 and
  4158, reported per seed and as the mean.
- **Speed** comes from the server's per-request records (`scripts/server_stats.py`): decode tokens per second
  per phase (think, answer), selection, refresh and swap latency.
- **Memory:** GPU memory is sampled by NVML every 0.1 s for the whole run; the peak is the sample maximum. The
  startup report gives the breakdown (bank, KV, weights, activation reserve).

## Configuration (`code` profile, [config/profiles.json](../config/profiles.json))

| | |
|---|---|
| keep-set | 5,018 of 10,240 seats (49%), per-layer quota |
| think keep-set | `cut(0.5 · static + 0.5 · midrun)`, refreshed every 1,056 thinking tokens |
| answer keep-set | post-think read |
| rescue | at most 1 dropped pick per token and layer, by the static-cut rule |
| nudging (`--ladder`) | on |
| requests decoding at once | 3 |
| GPU expert slots | 5,256 (8.66 GiB) |
| KV cache | 1.40 GB, 65,737-token context |
| pinned host expert tier | 17 GiB (the whole store) |

## LiveCodeBench v6

The method was measured twice, in two code bases:

- **research code:** the code base the method was developed in. It is not part of this repository.
- **this release:** a rewrite of it for publication.

Both run the same mechanism: the same prediction networks, the same selection steps, the same rescue rule and
the same nudging, on the same checkpoint, budget and seeds. They differ in the serving code around it and in the
benchmark client. What was checked between the two is listed under
[How to read the differences](#how-to-read-the-differences). The dense runs were made with the research code.

Problems solved, of 175:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| **dense**, no nudging, research code (measured, 1 boot per seed) | 133 | 131 | 125 | 129.7 (74.1%) |
| **masked + nudging**, research code (measured, 1 boot per seed) | 133 | 133 | 125 | 130.3 (74.5%) |
| **masked + nudging**, this release with lighteval (measured, 1 boot per seed) | 129 | 129 | 124 | 127.3 (72.8%) |
| Red Hat's published score (stock vLLM, whole model resident) | — | — | — | 74.67% |

A fourth run repeated seed 42 from a clean clone of this repository, installed with `setup/install.sh`, with the
175 requests spread over two servers on two GPUs (`runners/lcb/run_multi.sh 42 "0 1"`, measured, 1 boot per
server): 129 of 175, 61 of the 70 trained and 68 of the 105 held-out problems. It took 7.1 hours against 14.4 for
the single-server seed-42 run. GPU peak 15.21 GiB on both servers, host RAM peak 26.3 and 26.6 GiB. It is not part
of the means on this page.

### Trained and held-out problems

R\* is a trained network. The 175 problems split into two groups:

- **trained** (70 problems): the problem was part of R\*'s training data (66 of them for the answer network).
- **held out** (105 problems): the problem was kept out of the training data, on purpose. For these, R\*'s
  keep-sets are predictions for prompts it has never seen.

The split was made so that the benchmark shows both cases; `runners/lcb/trained_problems.json` lists the 70. The
same runs, split:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| **trained (70 problems)** | | | | |
| dense | 62 | 62 | 57 | 60.3 (86.2%) |
| masked + nudging, research code | 60 | 63 | 54 | 59.0 (84.3%) |
| masked + nudging, this release | 59 | 60 | 58 | 59.0 (84.3%) |
| **held out (105 problems)** | | | | |
| dense | 71 | 69 | 68 | 69.3 (66.0%) |
| masked + nudging, research code | 73 | 70 | 71 | 71.3 (67.9%) |
| masked + nudging, this release | 70 | 69 | 66 | 68.3 (65.1%) |

The two groups differ in difficulty (the held-out group has 54 hard problems of 105, the trained group 26 of 70),
so compare masked with dense inside a group, not one group with the other. On the held-out problems masked decode
is 1.0 problem below dense in the release and 2.0 above it in the research code; on the trained problems it is 1.3
below in both.

### What the rescue did

The rescue rule ([HOW-IT-WORKS.md §4](HOW-IT-WORKS.md#4-the-rescue-rule)) in the release runs, from the `cpu_experts`
counters in each run's `selections.jsonl` (measured, 1 boot per seed; the clean-clone run had 2 servers). A pick
is one of the router's 8 experts for one token at one layer.

| | seed 42 | seed 1234 | seed 4158 | seed 42, clean clone on two GPUs |
|---|---|---|---|---|
| generated tokens | 6.71 million | 6.50 million | 6.72 million | 6.64 million |
| picks outside the keep-set | 16.5% | 16.7% | 16.4% | 16.5% |
| picks rescued | 1.95% (41.9 million) | 1.97% (40.9 million) | 1.93% (41.4 million) | 1.95% (41.5 million) |
| picks dropped | 14.6% | 14.7% | 14.5% | 14.6% |
| token-and-layer positions with a rescue | 15.6% | 15.8% | 15.4% | 15.6% |
| rescues computed on the GPU / on the CPU | 27% / 73% | 27% / 73% | 27% / 73% | 27% / 73% |
| CPU rescues the GPU took over after the time limit | 5,213 | 2,650 | 294,557 | 1,425 |

The first three percentage rows are computed from the counters: the picks the GPU computed (`routed_terms`,
which includes the rescues it computed itself) and the rescues. The shares are of pick counts, not of routing
weight. Seed 4158 shared its host with other work, which is the likely reason for its takeovers (assumed).

### What pausing did

Pause and resume ([HOW-IT-WORKS.md §6](HOW-IT-WORKS.md#pause-and-resume)) in the release runs, from each run's
server log (measured, 1 boot per seed; the clean-clone run had 2 servers, added together):

| | seed 42 | seed 1234 | seed 4158 | seed 42, clean clone on two GPUs |
|---|---|---|---|---|
| pauses / resumes | 197 / 197 | 186 / 186 | 194 / 194 | 190 / 190 |
| requests paused at least once, of 175 | 128 | 123 | 129 | 126 |
| most requests paused at once, per server | 2 | 2 | 2 | 2 |
| tokens a paused request holds, mean | 16,220 | 16,476 | 16,421 | 16,604 |
| KV copied to host RAM over the run | 68 GiB | 65 GiB | 67 GiB | 67 GiB |
| scheduling steps a paused request waits, mean | 10,580 | 10,520 | 10,816 | 10,691 |
| waiting request-steps per decode step | 0.60 | 0.59 | 0.60 | 0.60 |
| requests decoding per step, mean | 1.94 | 1.97 | 1.93 | 1.95 |

The last three rows are computed. The first two use the scheduler's `resume_waits` counter, which counts every
scheduling step in which a paused request could not yet be resumed (a step with two requests waiting counts
twice); the third is the generated tokens divided by the decode steps. The time a request spends paused is not
recorded directly; at the runs' 61 to 67 decode steps per second the mean wait is between two and a half and three minutes.

### What the nudging did

Nudging ([HOW-IT-WORKS.md §5](HOW-IT-WORKS.md#5-nudging)) in the release runs, from
each run's `selections.jsonl` and `ladder.jsonl` (measured, 1 boot per seed; the clean-clone run had 2 servers):

| of 175 requests | seed 42 | seed 1234 | seed 4158 | seed 42, clean clone on two GPUs |
|---|---|---|---|---|
| reasoning reached 40,000 tokens (from there repetition is nudged) | 84 | 73 | 84 | 82 |
| reasoning ended by the hard nudge at 60,000 tokens | 43 | 39 | 51 | 50 |
| soft nudges written, all requests together | 24 | 21 | 29 | 23 |
| median reasoning length, tokens | 38,537 | 35,710 | 37,214 | 38,142 |
| median answer length after a hard nudge, tokens | 3,053 | 3,972 | 2,793 | 2,583 |
| median answer length, the other requests, tokens | 685 | 685 | 635 | 658 |
| after a hard nudge, answer cut off at the 64,000-token cap | 20 | 21 | 25 | 22 |
| other requests cut off at the cap | 1 | 0 | 0 | 0 |

The soft-nudge counts are distinct insertions: in these runs' records a request's events could be written more than
once, and repeated lines are counted once. After a hard nudge the model often keeps going in the answer, inside code comments. In the
clean-clone run, the 41 answers longer than 6,000 characters consist of 62% comment lines (35% in the other 134),
22 of them end without a closed code block, and 14 were solved (115 of the other 134). The other runs' answers
have not been broken down this way, and the masked configuration without nudging has not been run.

### How to read the differences

- The research-code runs used the same networks and the same selection code. The bundles shipped here store the
  query-tower weights as 16-bit floats, where the research code used 32-bit. Replaying the three research-code
  runs' saved reads through this release gives the same keep-set in 19,442 of 19,483 selections (99.8%): every
  static cut, and all but 35 of 17,908 refreshes, 3 of 525 first think keep-sets and 3 of 525 answer keep-sets.
  On seed 42 the 14 that differ do so by 1 seat of 5,018 in 10 cases and by 41 to 50 seats in 4. With the 32-bit
  weights every one of the 19,483 is bit-identical.
- Both research-code arms were scored with lighteval's LiveCodeBench scoring of the text after `</think>`. The
  release row runs lighteval end to end against the release server. Its 525 answers were scored a second time on
  an idle host, and every outcome was the same.
- Seed-to-seed spread is about 8 problems in each arm. The release is 3.0 problems per seed below the research-code
  runs and 2.3 below dense. The six masked runs together average 128.8 problems, against 129.7 dense. A permutation test over the six masked runs puts a gap of that size at 1.1 standard
  deviations: three seeds cannot tell it from no difference, and cannot rule out a small real one.
- Over the 175 problems, the release solved a problem more often than the research code on 16 and less often on 24.
- The 64,000-token cap is hit equally often on both sides: on 21, 21 and 25 answers in the release, and 19, 25
  and 23 in the research code.

## A lower budget on all 175 problems: 34%

The whole benchmark was run once more with the keep-set cut to 3,482 of the 10,240 seats (34%), three seeds, one
boot per seed and server (**measured**). Everything else is the `code` profile, including its 5,256 expert slots
on the GPU: `SERVER_ARGS='--budget 3482' bash runners/lcb/run_multi.sh <seed> "0 1"`, the 175 requests spread
over two servers on two GPUs.

Problems solved, of 175, next to the runs at 49% and the dense runs from above:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| dense, research code | 133 | 131 | 125 | 129.7 (74.1%) |
| masked + nudging at 49%, research code | 133 | 133 | 125 | 130.3 (74.5%) |
| masked + nudging at 49%, this release | 129 | 129 | 124 | 127.3 (72.8%) |
| **masked + nudging at 34%, this release** | **133** | **126** | **127** | **128.7 (73.5%)** |

Split into trained and held-out problems:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| **trained (70 problems)** | | | | |
| dense | 62 | 62 | 57 | 60.3 (86.2%) |
| 49%, this release | 59 | 60 | 58 | 59.0 (84.3%) |
| 34%, this release | 61 | 57 | 59 | 59.0 (84.3%) |
| **held out (105 problems)** | | | | |
| dense | 71 | 69 | 68 | 69.3 (66.0%) |
| 49%, this release | 70 | 69 | 66 | 68.3 (65.1%) |
| 34%, this release | 72 | 69 | 68 | 69.7 (66.3%) |

What the keep-set and the rescue rule did at 34%, from the same counters as
[above](#what-the-rescue-did), both servers of a seed together:

| | seed 42 | seed 1234 | seed 4158 | 49%, for comparison |
|---|---|---|---|---|
| generated tokens | 6.61 million | 6.53 million | 6.49 million | 6.50 to 6.72 million |
| picks outside the keep-set | 29.6% | 29.5% | 29.6% | 16.4 to 16.7% |
| picks rescued | 3.28% (69.5 million) | 3.27% (68.4 million) | 3.28% (68.1 million) | 1.93 to 1.97% |
| picks dropped | 26.3% | 26.2% | 26.4% | 14.5 to 14.7% |
| picks computed | 73.7% | 73.8% | 73.6% | 85.3 to 85.5% |
| rescues computed on the GPU / on the CPU | 63% / 37% | 63% / 37% | 63% / 37% | 27% / 73% |
| CPU rescues the GPU took over after the time limit | 2,534 | 1,235 | 2,523 | 1,425 to 294,557 |
| answers cut off at the 64,000-token cap | 23 | 25 | 22 | 21 to 25 |
| requests that reached the hard nudge (60,000 thinking tokens) | 43 | 44 | 43 | see [above](#what-the-nudging-did) |
| pauses, per server | 92 and 100 | 94 and 91 | 94 and 86 | see [above](#what-pausing-did) |
| GPU memory peak | 15.21 GiB | 15.21 GiB | 15.21 GiB | 15.17 to 15.21 GiB |
| host RAM peak, per server | 26.2 and 26.0 GiB | 26.3 and 25.9 GiB | 26.1 and 26.0 GiB | 26.3 and 26.6 GiB (clean-clone run) |
| run time, two servers | 6 h 44 min | 6 h 36 min | 6 h 34 min | 7.1 h (clean-clone run) |

- **The score does not move.** 128.7 at 34% lies between the two sets of runs at 49% (127.3 and 130.3) and one
  problem below dense. All of these are inside the seed-to-seed spread of about 8 problems. The same holds for the
  held-out problems taken alone.
- **The model really runs on fewer experts.** At 34% a quarter of the router's picks are never computed (26.3%,
  against 14.6% at 49%). The rescue rule restores 3.3% of the picks instead of 2.0%; it cannot do much more, since
  it restores at most one pick per token and layer. The shares are of pick counts, not of routing weight.
- **More of the rescues land on the GPU** (63% against 27%) because the bank has the same 5,256 slots for a smaller
  keep-set, so more of the experts outside the keep-set are resident.
- **What this does not show.** Memory and speed are those of the 49% profile: these runs kept its bank. Three
  seeds cannot detect a difference of a few problems. The next section goes one step lower on the whole
  benchmark; the [24-problem runs](#other-budgets-24-problems) go down to 4%.

## A quarter of the experts on all 175 problems: 24%

The [24-problem runs](#other-budgets-24-problems) put the start of the decline somewhere below 29% to 34%, and
cannot see problems that are stable at 49%. So the whole benchmark was run at 2,458 of the 10,240 seats (24%) as
well: three seeds, one boot per seed and server (**measured**), `SERVER_ARGS='--budget 2458' bash
runners/lcb/run_multi.sh <seed> "0 1"`, everything else as at 34%.

Problems solved, of 175:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| dense, research code | 133 | 131 | 125 | 129.7 (74.1%) |
| masked + nudging at 49%, this release | 129 | 129 | 124 | 127.3 (72.8%) |
| masked + nudging at 34%, this release | 133 | 126 | 127 | 128.7 (73.5%) |
| **masked + nudging at 24%, this release** | **133** | **124** | **128** | **128.3 (73.3%)** |
| trained (70 problems), 24% | 63 | 54 | 56 | 57.7 (82.4%) |
| held out (105 problems), 24% | 70 | 70 | 72 | 70.7 (67.3%) |

Split by how the problems behaved in the 12 earlier full runs ([FLIP24.md](FLIP24.md)):

| | seed 42 | seed 1234 | seed 4158 | mean | 34% | 49%, this release |
|---|---|---|---|---|---|---|
| the 24 of the subset | 17 | 11 | 14 | 14.0 | 12.0 | 11.3 |
| the other 151 | 116 | 113 | 114 | 114.3 | 116.7 | 116.0 |
| of the 93 solved in all 12 earlier runs, failed | 1 | 4 | 2 | | | |
| of the 21 solved in none, solved | 0 | 0 | 0 | | | |

The counters, both servers of a seed together:

| | seed 42 | seed 1234 | seed 4158 | 34%, for comparison |
|---|---|---|---|---|
| generated tokens | 6.28 million | 6.54 million | 6.49 million | 6.49 to 6.61 million |
| picks outside the keep-set | 41.6% | 41.7% | 42.1% | 29.5 to 29.6% |
| picks rescued | 4.96% (99.8 million) | 4.99% (104.5 million) | 5.05% (104.8 million) | 3.27 to 3.28% |
| picks dropped | 36.6% | 36.8% | 37.1% | 26.2 to 26.4% |
| picks computed | 63.4% | 63.2% | 62.9% | 73.6 to 73.8% |
| rescues computed on the GPU / on the CPU | 66% / 34% | 66% / 34% | 65% / 35% | 63% / 37% |
| CPU rescues the GPU took over after the time limit | 1,670 | 2,237 | 2,587 | 1,235 to 2,534 |
| answers cut off at the 64,000-token cap | 27 | 24 | 30 | 22 to 25 |
| requests that reached the hard nudge (60,000 thinking tokens) | 37 | 40 | 41 | 43 to 44 |
| pauses, per server | 80 and 99 | 92 and 99 | 94 and 95 | 86 to 100 |
| GPU memory peak | 15.17 GiB | 15.16 GiB | 15.16 GiB | 15.21 GiB |
| host RAM peak, per server | 26.1 and 26.1 GiB | 26.9 and 27.7 GiB | 26.4 and 26.3 GiB | 25.9 to 26.3 GiB |
| run time, two servers | 6 h 26 min | 6 h 43 min | 6 h 38 min | 6 h 34 min to 6 h 44 min |

- **The score is level with 34% and 49%.** 128.3 at 24%, against 128.7 and 127.3, with a spread of 4.5 problems
  between the three seeds. More than a third of the router's picks are never computed (36.6 to 37.1%).
- **The gain is in the 24 variable problems, the loss in the other 151.** The 24 solve 14.0 against 12.0 and 11.3;
  the other 151 solve 114.3 against 116.7 and 116.0, and two of the three seeds are at the low end of the 113 to
  119 those problems gave in the 12 earlier runs. Each difference is within what seeds do.
- **Seven failures among the 93 problems that no earlier run failed,** in three runs. Any new run can only lose
  there, so some are expected; what they are matters more than their number:
  - Four are correct programs that the harness cannot run. They read `sys.stdin.buffer`, and lighteval runs an
    answer inside its own process with a text stand-in for standard input that has no `.buffer`. Run as programs,
    all four pass every test of their problem (`abc393_f` in seeds 1234 and 4158, `abc395_f` and `abc399_f` in
    seed 1234; **measured**, one run each). They count as failed here, as lighteval scored them.
  - Three are the model's own: wrong output (`abc391_g`, seed 42), a crash from a wrong library call
    (`abc395_e`, seed 1234), and an answer that went into a loop (`abc391_a`, seed 4158).
- **Six answers read binary standard input, and all six were scored as failed.** Five in seed 1234, one in seed
  4158. No answer does so in the six runs of this release at 34% and 49%. Whether that is chance in the sampling
  or a change in the model's coding habits at this budget, three runs cannot say.
- **One answer looped to the token cap on an easy problem.** In `abc391_a` (seed 4158) the model wrote a correct
  program, mistyped one string in a second copy, and repeated the correction about a thousand times: 132,633
  characters of answer. The nudging acts on the reasoning only. Long answers are not new at this budget (one of
  64,818 characters at 49%), but this is the longest in the nine runs and the only one on a problem that every
  earlier run solved.
- **What this does not show.** The same as at 34%: memory and speed are those of the 49% profile, and three seeds
  cannot detect a difference of a few problems. No budget below 24% has been run on the whole benchmark.

## Other budgets (24 problems)

The benchmark above is measured at one budget. To see how the score moves with the budget, 24 of the 175
problems were run at nine budgets from 16% to 63%, with seeds 42, 1234 and 4158: 27 runs, one boot each
(**measured**). To find where the score breaks down, four lower budgets were added afterwards: 12% and 8% with the
three seeds, 6% and 4% with seed 42 only (8 more runs, **measured**). The 24 are the problems whose outcome varied most between research-code runs at 49%, 13 of them
trained and 11 held out. They were chosen because a change in quality should show there first; they say nothing
about the other 151 problems, and their solve rate (about half) is not the benchmark's. [FLIP24.md](FLIP24.md)
gives the case for the choice and what the subset can and cannot show.

The 24 problems, by LiveCodeBench question id ([runners/lcb/flip24.json](../runners/lcb/flip24.json)):

- **trained (13):** 3733, 3770, 3777, 3794, 3801, abc389_e, abc389_f, abc390_e, abc390_g, abc391_d, abc400_d,
  arc194_e, arc196_b
- **held out (11):** 3674, 3697, 3701, 3717, 3771, 3779, 3789, abc397_f, arc190_d, arc192_e, arc195_e

To run it again ([RUNNING.md](RUNNING.md#a-subset-at-other-budgets)):

```bash
DEVICES="0 1" bash runners/lcb/budget_study.sh    # the six budgets from 29% up: 18 runs of about 3 hours each
DEVICES="0 1" BUDGETS="2458 2048 1638" bash runners/lcb/budget_study.sh    # the three below
DEVICES="0 1" BUDGETS="1229 819" bash runners/lcb/budget_study.sh         # 12% and 8%
DEVICES="0 1" BUDGETS="614 410" SEEDS="42" bash runners/lcb/budget_study.sh # 6% and 4%, one seed
~/.apareto/venv-lcb/bin/python runners/lcb/summarize_subset.py ~/.apareto/results/lcb/lcb_flip24_b*
```

![Problems solved against the budget and against the share of router picks computed](img/budget_study.png)

![Per budget, the share of the router's picks inside the keep-set, rescued, and dropped](img/pick_fate.png)

| budget (experts kept) | router picks computed | solved, all 24 | solved, trained (13) | solved, held out (11) |
|---|---|---|---|---|
| 4% (410), seed 42 only | 15.5% | 2 | 2 | 0 |
| 6% (614), seed 42 only | 29.3% | 5 | 3 | 2 |
| 8% (819) | 35.7% | 6.0 ± 2.6 | 4.0 ± 1.7 | 2.0 ± 1.0 |
| 12% (1,229) | 46.1% | 6.0 ± 2.6 | 3.0 ± 2.6 | 3.0 ± 1.0 |
| 16% (1,638) | 53.9% | 11.0 ± 3.5 | 7.0 ± 2.6 | 4.0 ± 1.0 |
| 20% (2,048) | 59.0% | 9.7 ± 2.9 | 4.7 ± 2.1 | 5.0 ± 1.0 |
| 24% (2,458) | 65.0% | 13.7 ± 2.5 | 7.0 ± 1.7 | 6.7 ± 1.5 |
| 29% (2,970) | 70.3% | 10.0 ± 2.6 | 6.3 ± 0.6 | 3.7 ± 2.5 |
| 34% (3,482) | 75.4% | 12.0 ± 2.0 | 7.7 ± 3.1 | 4.3 ± 2.3 |
| 42% (4,301) | 81.5% | 11.3 ± 1.5 | 5.7 ± 2.1 | 5.7 ± 0.6 |
| 49% (5,018) | 86.4% | 10.0 ± 1.7 | 6.3 ± 1.5 | 3.7 ± 2.1 |
| 56% (5,734) | 89.9% | 12.7 ± 4.6 | 7.3 ± 1.5 | 5.3 ± 3.2 |
| 63% (6,451) | 92.6% | 12.0 ± 2.0 | 7.3 ± 2.3 | 4.7 ± 1.2 |

Mean ± standard deviation over the three seeds. "Router picks computed" is the share of the router's picks that
were inside the keep-set or restored by the rescue rule; the rest were dropped.

Every run, as problems solved of 24 (trained / held out):

| budget | seed 42 | seed 1234 | seed 4158 |
|---|---|---|---|
| 4% (410) | 2 (2 / 0) | not run | not run |
| 6% (614) | 5 (3 / 2) | not run | not run |
| 8% (819) | 8 (5 / 3) | 7 (5 / 2) | 3 (2 / 1) |
| 12% (1,229) | 9 (6 / 3) | 5 (1 / 4) | 4 (2 / 2) |
| 16% (1,638) | 7 (4 / 3) | 13 (8 / 5) | 13 (9 / 4) |
| 20% (2,048) | 8 (4 / 4) | 13 (7 / 6) | 8 (3 / 5) |
| 24% (2,458) | 14 (6 / 8) | 11 (6 / 5) | 16 (9 / 7) |
| 29% (2,970) | 12 (6 / 6) | 7 (6 / 1) | 11 (7 / 4) |
| 34% (3,482) | 14 (11 / 3) | 10 (7 / 3) | 12 (5 / 7) |
| 42% (4,301) | 11 (5 / 6) | 10 (4 / 6) | 13 (8 / 5) |
| 49% (5,018) | 11 (5 / 6) | 8 (6 / 2) | 11 (8 / 3) |
| 56% (5,734) | 10 (7 / 3) | 10 (6 / 4) | 18 (9 / 9) |
| 63% (6,451) | 14 (10 / 4) | 12 (6 / 6) | 10 (6 / 4) |

- **Roughly level from a budget of around 29% to 34% upwards.** The fitted saturating exponential (below) is within 5% of
  its level from a budget of 33% and within 10% from 25%. Even over the wider range from 16% up, a trend cannot
  be shown: the correlation of problems solved with the budget over the 27 runs
  from 16% up is 0.11. Straight lines fitted to those 27 runs rise by 0.19 ± 0.33 problems per 10
  points of budget for all 24, by 0.20 ± 0.24 for the trained problems and by −0.01 ± 0.23 for the held-out ones;
  against the picks computed the slopes are 0.22 ± 0.39, 0.22 ± 0.29 and −0.01 ± 0.28. Every slope is smaller than
  its standard error. The lowest mean is at 20% (9.7), the highest at 24% (13.7), and 16% (11.0) lies between the means at
  49% and 34%. Single runs range from 7 to 18 solved; the spread between seeds at one budget is larger than the
  spread between the budget means.
- **Below that the score declines, steeply under 16%.** 12% and 8% both solve 6.0 ± 2.6 of 24, about half of what the budgets from 16%
  up solve (9.7 to 13.7), and all six of their runs are below the lowest budget mean above them. On seed 42 alone, 6%
  solves 5 and 4% solves 2, with no held-out problem solved at 4%. The largest drop between neighbouring budgets is from 16% to 12%: at 16% the
  three seeds gave 7, 13 and 13, at 12% they gave 9, 5 and 4. With three seeds a side this is a difference of 5
  problems against a standard error of about 2.5, so the means alone do not settle where the decline starts; that 4%
  has collapsed is settled.
- **The shape is a rise that levels off, and the runs cannot say which one.** The figure draws two shapes fitted
  to the 35 single runs. A saturating exponential, `level × (1 − exp(−budget / scale))`, gives for all 24 problems
  a level of 12.0 solved and a scale of 10.9 budget points: 90% of the level at a budget of 25%, 95% at 33%. For
  the trained problems the level is 7.0, for the held-out ones 5.0, with the same scale within a point. A
  logarithm, `a + b × ln(budget)`, gives 2.2 more problems solved per doubling of the budget (1.2 trained, 0.9
  held out) and no level. Compared by how well each predicts a budget left out of the fit, the exponential
  (error 2.73 problems) and the logarithm (2.88) are both close to the runs' own noise of 2.6; a level with a
  sharp knee (2.96), a straight line (3.27) and a constant (3.73) are worse, the last two clearly (AICc 11 and 20
  above the best). A square root is rejected: it predicts 18.4 solved with all experts, where the dense model
  solved 13.0 ± 1.0 (15, 12 and 12); the exponential predicts 12.0 and the logarithm 14.4. Against the picks
  computed the two shapes coincide above 40% and neither levels off inside the measured range.
- **The picks computed do follow the budget,** from 54% to 93% between 16% and 63%, and differ by less than one
  point between seeds. On these problems, dropping up to 46% of the router's picks did not change the score by
  more than the run-to-run noise. At 12% the dropped share is 54%, at 8% 64%, at 6% 71% and at 4% 85%. At the low
  budgets the rescue rule carries a growing part of what is computed: 8.1% of all picks at 12%, 11.0% at 4%,
  where only 4.5% of the picks are inside the keep-set.
- **What this does not show.** Three seeds on 24 problems cannot detect a small effect. Problems that are stable
  at 49% could start to fail at a lower budget, and this subset would not see it. Only 49%, 34% and 24% have a result
  on all 175 problems ([24%](#a-quarter-of-the-experts-on-all-175-problems-24)). At 34% and below, most of the keep-set is the same for every prompt
  ([below](#how-much-of-the-keep-set-is-prediction)), so the low budgets say how few experts these problems
  need more than they say about the prediction.
- **Settings.** Everything except `--budget` is the `code` profile, including its 5,256 expert slots on the GPU,
  so these runs measure the score at each budget, not the memory or speed of a smaller card. 410, 614, 819, 1,229,
  1,638, 2,048, 2,458 and 2,970 are not budgets the bundles list; their per-layer quotas come from `interpolate_quota`
  ([HOW-IT-WORKS.md §3](HOW-IT-WORKS.md#3-rankfield-r)).

### How many experts one request touches

The budget is the size of the keep-set at one moment. Over a request the keep-set is renewed at every refresh,
and the rescue rule may compute any expert, so a request touches more experts than its budget. Two boots with
the routing log on (`--routing-log`), one request each, 2,499 generated tokens, all of them reasoning
(**measured**, 1 boot and 1 request per row):

| budget | picks inside the keep-set | picks rescued | picks dropped | distinct experts in a keep-set | distinct experts rescued | distinct experts computed, of 10,240 |
|---|---|---|---|---|---|---|
| 16% (1,638) | 44.8% | 7.5% | 47.7% | 1,878 | 4,421 | 5,877 (57%) |
| 4% (410) | 19.8% | 11.3% | 68.9% | 523 | 4,684 | 4,984 (49%) |

- **The rescue rule reaches about half of all experts in one short request,** at both budgets. It restores at
  most one pick per token and layer, but over 2,499 tokens and 40 layers those picks fall on more than 4,000
  different experts. At 16%, 3,999 of the 4,421 rescued experts were never in a keep-set of the request.
- **So a low budget does not mean that few experts are used.** It means that few are in place at once and that
  most picks outside them are dropped. The memory a request needs follows the budget; the set of experts whose
  weights it reads does not.
- **What this is not.** One request per budget, with two refreshes, and no answer phase. It has not been
  measured at 49% or 34%, where fewer picks fall outside the keep-set, and not on a full-length request.
  `tests/check_rescue_log.py` on the two logs: 99.974% and 99.987% of token-layers agree with the rule and no
  rescue is illegal; the gate prints FAIL for both because the request has no answer tokens to check.

## How much of the keep-set is prediction

The benchmark compares masked decode with the dense model. It does not compare the predicted keep-set with a
simpler one. This measurement does, by coverage: the share of the router's picks that a keep-set contains.

![Coverage against the budget for the predicted, served, fixed and other-problem keep-sets and the best possible one; and the same as points above the fixed keep-set](img/coverage.png)

The server was booted with every expert in the keep-set (`--budget 10240`, one request at a time, nudging off)
and the routing log on, and generated 1,000 tokens for each of 10 LiveCodeBench v6 problems in the benchmark's
prompt format and sampling settings, seed 42: 5 trained (3832, 3793, abc395_a, abc388_c, abc393_d) and 5 held out
(3811, 3795, abc392_a, abc396_c, arc194_c). The log holds each token's 8 router picks and their routing weights in
all 40 layers, 999 tokens per problem; the features R\* read at the end of prefill were saved alongside. Keep-sets
were then computed offline with `scripts/rstar_emit.py` and the shipped bundles (**measured**, 1 boot). Per
budget, the share of all picks, and of their routing weight, that lies inside:

- **A** the keep-set R\* predicts from the problem's own read (the think bundle);
- **S** the keep-set the server uses for the first stretch of thinking: the think and midrun bundles' rankings
  for the same read, blended 0.5 / 0.5;
- **B** a keep-set that is the same for every prompt: the bundle's prompt-independent ranking (`Selector.prior`),
  cut to the budget;
- **C** the keep-set predicted for another problem (the next in the list above);
- **D** the upper bound: per layer, the quota's number of experts this request picked most often.

| budget | A picks / weight | S | B | C | D |
|---|---|---|---|---|---|
| 20% (2,048) | 54.6 / 58.6 | 56.2 / 60.4 | 53.4 / 57.7 | 52.7 / 56.7 | 71.0 / 74.0 |
| 24% (2,458) | 60.6 / 64.7 | 62.3 / 66.5 | 59.2 / 63.6 | 58.6 / 62.8 | 76.2 / 79.0 |
| 29% (2,970) | 67.1 / 71.1 | 68.8 / 72.8 | 65.9 / 70.2 | 65.1 / 69.2 | 81.4 / 84.0 |
| 34% (3,482) | 72.8 / 76.4 | 74.3 / 77.9 | 71.6 / 75.7 | 70.9 / 74.7 | 85.6 / 87.8 |
| 42% (4,301) | 79.9 / 82.9 | 81.1 / 84.0 | 79.0 / 82.5 | 78.2 / 81.5 | 90.6 / 92.2 |
| 49% (5,018) | 84.8 / 87.1 | 85.9 / 88.2 | 83.9 / 86.8 | 83.2 / 85.8 | 93.7 / 94.9 |
| 56% (5,734) | 88.7 / 90.5 | 89.7 / 91.5 | 88.1 / 90.3 | 87.2 / 89.2 | 95.9 / 96.7 |
| 63% (6,451) | 91.8 / 93.1 | 92.7 / 94.0 | 91.3 / 93.0 | 90.7 / 92.2 | 97.5 / 98.1 |

Split, share of picks:

| | A | S | B | C | D |
|---|---|---|---|---|---|
| 34%, trained (5 problems) | 73.9 | 76.0 | 71.4 | 70.5 | 85.1 |
| 34%, held out (5 problems) | 71.6 | 72.6 | 71.8 | 71.2 | 86.1 |
| 49%, trained | 85.5 | 87.1 | 83.9 | 83.0 | 93.4 |
| 49%, held out | 84.0 | 84.6 | 83.9 | 83.4 | 93.9 |

- **The fixed keep-set covers nearly as much as the predicted one.** A is about 1 point above B at every budget,
  and 2 above the keep-set of another problem.
- **The prediction helps on problems it was trained on, not on the held-out ones.** At 34%, A is 2.5 points above
  B on the trained problems (S: 4.6) and 0.2 below it on the held-out ones (S: 0.8 above). Per problem the
  difference A − B ranges from −3.5 to +4.8 points.
- **There is room above all of them.** The upper bound is 13 points above A at 34% and 9 at 49%.
- **Coverage is not the score.** With the research code, a fixed keep-set and predicted keep-sets were not
  separated by the number of problems solved; that comparison has not been repeated with this release.
- **What this does not show.** Ten problems and one seed. Only the first 1,000 generated tokens, with one read:
  the served system reads again every 1,056 thinking tokens and once more for the answer, and neither is measured
  here. LiveCodeBench is one domain, where one fixed set of experts may fit every request; a mixed workload is
  not measured.

The recorded picks and features are in [results/coverage_nvfp4](../results/coverage_nvfp4), and
`python3 scripts/keepset_coverage.py` computes these tables from them, at any budget.

The read itself was checked on the first problem: per tap, the features' mean and spread against the bundle's
own statistics are −0.04 to 0.04 and 0.91 to 1.89, so the features are the ones the predictor expects.

## Output length against the budget

Does the model write more when it runs on fewer experts? Tokens generated per problem, reasoning and answer
together (**measured**). The masked figures are the server's per-request counts (`decode_phases` in each run's
`selections.jsonl`); the dense figures are the completion lengths the research code recorded for its runs.

All 175 problems, mean tokens per problem:

| | seed 42 | seed 1234 | seed 4158 | mean |
|---|---|---|---|---|
| dense, research code, no nudging | 33,408 | 32,838 | 33,708 | 33,318 |
| masked + nudging at 49%, this release | 38,359 | 37,124 | 38,387 | 37,957 |
| masked + nudging at 34%, this release | 37,787 | 37,309 | 37,085 | 37,394 |
| masked + nudging at 24%, this release | 35,907 | 37,382 | 37,089 | 36,793 |

Long requests, of 175 (seeds 42 / 1234 / 4158):

| | reached 60,000 tokens | cut off at the 64,000-token cap |
|---|---|---|
| dense | 28 / 29 / 30 | 25 / 24 / 23 |
| 49% | 43 / 39 / 51 | 21 / 21 / 25 |
| 34% | 43 / 44 / 43 | 23 / 25 / 22 |
| 24% | 37 / 40 / 41 | 27 / 24 / 30 |

![Tokens generated per problem and requests ended by the hard nudge, per budget, on the 24 problems](img/output_length.png)

The [24 problems](#other-budgets-24-problems), mean over the three seeds of each budget:

| budget | tokens per problem | median reasoning tokens | requests of 24 ended by the hard nudge | of 24 cut off at the cap |
|---|---|---|---|---|
| dense | 51,239 | not split | no nudging | 5.0 |
| 4% (410), seed 42 only | 53,965 | 46,511 | 11 | 14 |
| 6% (614), seed 42 only | 50,052 | 49,640 | 9 | 9 |
| 8% (819) | 49,918 | 47,585 | 7.7 | 7.7 |
| 12% (1,229) | 51,348 | 52,480 | 8.3 | 5.7 |
| 16% (1,638) | 53,226 | 55,883 | 10.0 | 4.7 |
| 20% (2,048) | 52,727 | 53,435 | 9.3 | 3.3 |
| 24% (2,458) | 55,117 | 57,120 | 10.0 | 5.0 |
| 29% (2,970) | 57,054 | 58,993 | 13.0 | 6.3 |
| 34% (3,482) | 58,086 | 59,708 | 14.0 | 6.7 |
| 42% (4,301) | 58,098 | 59,950 | 13.7 | 6.0 |
| 49% (5,018) | 58,195 | 60,008 | 14.7 | 8.7 |
| 56% (5,734) | 58,531 | 59,297 | 14.0 | 5.7 |
| 63% (6,451) | 58,150 | 59,994 | 13.7 | 4.0 |

- **Masked decode writes 10% to 14% more than the dense model,** some 3,500 to 4,600 tokens per problem on the
  whole benchmark, and more requests run long: 37 to 51 of 175 reach 60,000 tokens against 28 to 30 dense. The
  number cut off at the cap is about the same (21 to 30 against 23 to 25), since the hard nudge closes the
  reasoning at 60,000.
- **The extra length does not grow as the budget falls.** 24%, 34% and 49% are within 3% of each other on the whole benchmark, and on the
  24 problems every budget from 63% down to 29% lies between 57,000 and 58,600 tokens per problem, with single
  seeds further apart than the budgets. Below 29% the output gets shorter, not longer: 52,700 to 55,100 tokens
  per problem at 16% to 24%, with fewer requests reaching the hard nudge (9 to 10 of 24 against 13 to 15). In one
  request at 16% the model closed its reasoning after 4 tokens and wrote a 14,491-token answer, and in one at
  12% after 35 tokens; no other request of the 35 runs has fewer than 100 reasoning tokens. From 12% down the
  output is about as long as the dense model's (49,900 to 51,300 tokens per problem at 12% to 6%), but more of
  it is cut off at the cap: 5.7 of 24 requests at 12%, 7.7 at 8%, 9 at 6% and 14 at 4%, against 3.3 to 8.7 at the budgets above.
- **What this does not show.** The dense runs differ from the masked ones in code base and in nudging as well as
  in masking, so the extra length is not the effect of masking alone; nudging should shorten output, not lengthen it
  (assumed). What the additional text consists of has not been examined. The 24 problems are long by selection:
  their median reasoning sits at the hard nudge, which leaves them little room to get longer.
- **For speed this means** a masked run takes 10% to 14% longer per problem than its tokens per second alone
  would suggest.

## Speed and memory (`code` profile)

This is a proof that the experts can be predicted, not an optimised server. Three things to keep in mind when
reading the speeds:

- **No MTP.** The model's multi-token-prediction head (speculative decoding) is not used; every token is one
  full forward pass.
- **A 64k context.** The server is sized for 64,000 generated tokens after the prompt (a 65,737-token context),
  and the KV cache for that is allocated in every configuration below.
- **Placement is not tuned.** Which experts sit in GPU memory and which are read from host RAM or computed on
  the CPU follows the prediction in the simplest way. MTP and better RAM/VRAM placement are where further speed
  would come from; neither is attempted here.

### Throughput

Up to, in tokens per second:

| setup | requests at once | tokens per second |
|---|---|---|
| 16 GB, 64k context | 3 | **215 aggregate** |
| 16 GB, 64k context | 1 | **104** |
| 12 GB (simulated), 64k context | 1 | **75** |
| 8 GB (simulated), 32k context | 1 | **49** |

- "Up to" is the highest of vLLM's 10-second generation-throughput readings in a run; for one request it is
  close to the rate over the whole request.
- The 12 GB, 8 GB and three-request figures add `--cpu-experts cores=auto:6,absent=cpu,admit=off`: an expert of
  the keep-set that is not in GPU memory is computed on the CPU, and the contents of GPU memory stay fixed
  during decode. **Only speed has been measured with this setting**; the figures with the setting the
  LiveCodeBench score was measured with are in the [appendix](#appendix-speed-with-the-benchmarked-setting).
- **12 GB and 8 GB** are a 16 GB RTX 5070 Ti with 3.98 and 7.96 GiB held by another process: a smaller memory
  budget on this GPU's compute, not a smaller card's speed. Budgets: [MEMORY.md](MEMORY.md#a-12-gb-card-simulated).
- **The test machine limits the transfers and the CPU compute.** Intel Core i7-9700K (8 cores, no
  hyper-threading, AVX2), Intel Z390 chipset (ASUS PRIME Z390-A), 96 GB of DDR4 running at 2,666 MT/s in dual channel
  (2 × 32 GB + 2 × 16 GB), two RTX 5070 Ti, each on 8 PCIe
  3.0 lanes. Reading experts from host RAM, and prefill, go over that link; a card on 16 lanes or a
  newer PCIe generation has two to several times the bandwidth.

## Correctness gates on this release

| gate | result |
|---|---|
| selection replay: the research-code run's saved reads through this release's selector (175 requests, seed 42) | bit-identical: 175 static cuts, 175 first think keep-sets, 6,018 refreshes, 175 answer keep-sets |
| per-layer quota at every budget 1..10,240 (`tests/test_quota.py`) | pass: exact sums, listed budgets reproduced, 10,240 = every expert |
| CPU-expert and rescue kernels (`tests/nvfp4/test_cpu_experts.py`) | 19 of 19 pass |
| rescue rule on a served run (`tests/check_rescue_log.py`, 6 problems, `--routing-log`) | pass: 99.990% (think) and 99.968% (answer) of token-layers match the rule exactly, 0 illegal rescues |
| prompt parity: lighteval's 175 prompts, rendered by the server's chat template, vs the research-code runs' prompts | identical, token for token |
| parameters: `--budget 4800`, `--max-num-seqs 1`, `--cpu-rescue off`, `--midrun-every 0`, `--ladder off` (`tests/smoke_server.py`) | each boots, serves and selects at its budget |
| peak GPU memory, 6-problem smoke | 15.18 GiB (NVML device total) |
| audited serving run (6 problems, 3 decoding at once, a forced pause every 1,024 tokens, exact audits injected from outside the tree): dispatch | 92,454 of 92,454 per-step checks clean: every allowed pick ran with its own expert's weights (bank slot or pinned host record), every disallowed pick was dropped, every rescue was the rule's pick for that request |
| same run: pause and resume | 85 forced pauses = 85 expected, 85 resumes, 170 of 170 KV onloads read back byte for byte |
| same run: selection | every keep-set the server used (7 think, 83 mid-run, 2 answer) equals the selector replayed offline on that request's read |
| same run: answer swap and expert tiers | 2 of 2 swaps at `</think>`; 0 NVMe reads, 0 short admissions, 0 forced ring waits |
| full runs: pause and resume (server log totals) | 197 / 186 / 194 pauses, all resumed, no request left paused; offloads = onloads (394 / 372 / 388); 0 errors |

### After the release cleanup

The release was cut down to the served pipeline, and its environments, caches and run outputs moved out of the
tree to `$APARETO_HOME`. Removed: the earlier compact and pool engines, the root bundle and thinking-off serving,
the seat ranking (the stores are packed and warmed in expert-id order), speculative decoding, GPU prefetch, and
the verification code (now injected from outside the tree). These gates were rerun on the result:

| gate | result |
|---|---|
| selection replay (175 requests, seed 42) | bit-identical: 175 static cuts, 175 first think keep-sets, 6,018 refreshes, 175 answer keep-sets |
| quota (`tests/test_quota.py`), bundle manifests (`tests/check_bundles.py`) | pass |
| CPU-expert and rescue kernels (`tests/nvfp4/test_cpu_experts.py`, idle machine) | 19 of 19 pass (P1 timing p50 82.0 µs) |
| smoke (`tests/smoke_server.py`): default, and `--budget 4800`, `--max-num-seqs 1`, `--cpu-rescue off`, `--midrun-every 0`, `--ladder off` | each boots, serves, selects at its budget, refreshes on schedule |
| refusals: thinking off, `select=false`, another budget, a raw prompt without the thinking-on generation prompt | each refused with an error; the server keeps serving |
| audited serving run (6 problems, 3 at once, a forced pause every 1,024 tokens): dispatch | 83,304 of 83,304 per-step checks clean |
| same run: pause and resume; selection; swap and tiers | 76 forced pauses = 76 expected, 76 resumes, 152 of 152 KV onloads byte for byte; 84 keep-sets (7 think, 75 mid-run, 2 answer) equal the offline replay; 2 of 2 swaps, 0 NVMe reads, 0 short admissions |
| peak GPU memory (NVML device total), 6 problems, 3 at once | 15.19 GiB (2 boots) |

### After the bundles were reduced to their interface

The R\* bundles were then re-encoded to hold only what the network reads (the file and array names in
[SELECTION.md](SELECTION.md#5-the-bundles)), the midrun rank tables were stored as 8-bit integers (every value
already fit), the query-tower weights as 16-bit floats, and multi-turn KV reuse was taken out of the tree. These gates were rerun on the result:

| gate | result |
|---|---|
| selection replay, all three research-code seeds (525 requests), 32-bit tower weights | bit-identical: 525 static cuts, 525 first think keep-sets, 17,908 refreshes, 525 answer keep-sets |
| the same replay with the shipped 16-bit tower weights | 19,442 of 19,483 keep-sets identical; 41 differ (35 refreshes, 3 first think keep-sets, 3 answer keep-sets) |
| quota (`tests/test_quota.py`), bundle manifests (`tests/check_bundles.py`) | pass |
| smoke (`tests/smoke_server.py`, defaults, 1 boot) | boots, serves, selects at 5,018, refreshes on schedule, refuses what it should |
| audited serving run (6 problems, 3 at once, a forced pause every 1,024 tokens, 1 boot): dispatch | 86,753 of 86,753 per-step checks clean |
| same run: pause and resume; selection; swap and tiers | 80 forced pauses = 80 expected, 80 resumes, 160 of 160 KV onloads byte for byte; 88 keep-sets (7 think, 78 mid-run, 3 answer) equal the offline replay; 3 of 3 swaps, 0 NVMe reads, 0 short admissions |
| same run: memory | GPU peak 15.20 GiB; host RAM peak 25.9 GiB ([MEMORY.md](MEMORY.md)) |
| parameters (`tests/smoke_server.py`): `--budget 4800`, `--max-num-seqs 1`, `--cpu-rescue off`, `--midrun-every 0`, `--ladder off` | each boots, serves, selects at its budget, refreshes on schedule (none with `--midrun-every 0`) |

Recorded, not gated (decoding is not guaranteed to repeat token for token): with one request at a time and the
rescue off, the same 6 problems at seed 42 gave the same tokens before and after the cleanup and on both GPUs
(2 boots each). With three at once and the rescue on, two boots agree on every prefill read and first think
keep-set and then diverge, as before the cleanup: the first rescue can be served on the CPU in one boot and on the
GPU in the other, depending on which experts the bank holds.

## Appendix: speed with the benchmarked setting

The LiveCodeBench score was measured with the profile as it is: an expert of the keep-set that is not in GPU
memory is read from host RAM and copied in. The throughput table above adds the `--cpu-experts` setting where
experts do not fit. Both, up to, in tokens per second:

| setup | requests at once | profile setting (benchmarked) | with the CPU computing the experts that do not fit |
|---|---|---|---|
| 16 GB, 64k context | 3 | 196 aggregate (160 over a whole request) | 215 aggregate (180 over a whole request) |
| 16 GB, 64k context | 1 | 104 | no gain: every expert of the keep-set is already in GPU memory, so the CPU has none to compute (decode rate 113 against 109 on the same short request, 1 boot each) |
| 12 GB (simulated), 64k context | 1 | 47 | 75 |
| 8 GB (simulated), 32k context | 1 | 13 | 49 |

- With the CPU setting, the CPU did 3.6% of the expert computations at 16 GB with three requests, 27% at 12 GB
  and 67% at 8 GB, with no timeouts. The CPU kernel computes from 8-bit inputs, and the LiveCodeBench score has
  not been measured with the CPU doing this share of the work.
- Moving experts to the CPU that would fit in GPU memory is slower: one request on 16 GB with the bank cut to
  4,500 slots and 6.8% of the expert computations on the CPU decoded at 101 tokens per second against 109.
- Each cell is 1 boot on short requests (1,500 to 2,000 generated tokens of one problem per request), except the
  16 GB profile cells: the three-request figure over a whole request is 158 to 165 on the three full
  LiveCodeBench runs (3 boots), and the one-request figure is 62,397 tokens in 602 s over five problems.

### Per-request detail (benchmarked setting)

| | research code, seed 42 (measured, 1 boot) | this release, seeds 42 / 1234 / 4158 (measured, 3 boots) |
|---|---|---|
| think decode tok/s per request, median | 43.4 | 45.3 / 47.0 / 41.2 |
| answer decode tok/s per request, median | 70.1 | 53.5 / 50.3 / 50.1 |
| answer decode tok/s, all requests' tokens over their seconds | 49.7 | 65.6 / 64.0 / 55.0 |
| longest request, decode time | 1,866 s (64,000 tokens) | 1,796 s (64,000 tokens) / 1,673 s (64,000) / 1,902 s (52,433) |
| refresh (probe + read + load), median / p90 | 0.20 s / 0.23 s | 0.17 / 0.19 s, 0.17 / 0.19 s, 0.16 / 0.19 s |
| peak GPU memory (NVML, device total) | 15.19 GiB | 15.18 / 15.17 / 15.21 GiB |

All columns come from `scripts/server_stats.py` on each run's records, the research code's included. Answer phases are
short (median about 850 tokens), so a request's answer rate depends mostly on what the other two decoding requests
are doing at that moment. The per-request median and the token-weighted rate move in opposite directions between
the two harnesses. Seed 4158 shared its host with other GPU work for most of its run, which is the likely reason its
think rate is lower (assumed).
