![A quarter of the experts is all you need: Qwen3.6-35B-A3B at up to 119 tokens per second on an 8 GB RTX 3070 Ti and 215 on a 16 GB RTX 5070 Ti; LiveCodeBench v6, 129.7 of 175 solved with the full model and 128.3 with 24% of the experts in use at a time](docs/img/header.png)

# Apareto loading PoC

**A Mixture-of-Experts model can generate with a quarter of its experts in use at any moment, predicted per
request, and keep its score.**

| Qwen3.6-35B-A3B, 64k context, no MTP, stock vLLM | one request | batched |
|---|---|---|
| RTX 3070 Ti, 8 GB | 89 tok/s | 119 tok/s |
| RTX 5070 Ti, 16 GB | 104 tok/s | 215 tok/s |

| LiveCodeBench v6, solved of 175, mean of three seeds | |
|---|---|
| full model | 129.7 |
| 24% of the experts | 128.3 |

Speeds are peaks; batched is two requests at once on the 8 GB card and three on the 16 GB card
([the setups](#what-it-makes-possible)). Two videos explain the method:
[Apareto Loading explained](https://www.youtube.com/watch?v=5l_N051JrLU) and
[Midrun & Rescue](https://www.youtube.com/watch?v=N6ZVLoG_lWw).

This repository is a proof of concept of choosing that set per request. A small network reads the model's
key/value cache entries and its hidden (residual) stream at a few layers, and ranks the model's 10,240 experts
for the request. It does so when the prompt has been read, again every 1,056 tokens while the model thinks, and
once more before the answer. How many experts to keep is a parameter. With it set to half of them, to a
third or to a quarter, the model generates on the predicted set, plus at most one pick per token and layer that a
fixed rule restores from outside it, and scores within seed-to-seed spread of the full model. At a quarter, 58% of
the router's picks fall inside the set, 5% are restored by the rule, and 37% are never computed.
What the benchmark shows about the prediction itself, and what it does not, is
[stated below](#what-the-benchmark-does-not-show).

![Problems solved against the share of experts kept: the score is roughly level from a budget of about 30% up to 63% and declines below it](docs/img/budget_curve.png)

The main result in one picture: 24 benchmark problems run at thirteen budgets from 4% to 63% of the experts. The
score stays roughly level down to around 29% to 34% of the experts and declines below that, steeply under 16%.
The whole benchmark, at a half, a third and a quarter of the experts, is [below](#the-evidence); every budget of this
graph is in [docs/RESULTS.md](docs/RESULTS.md#other-budgets-24-problems).

## Why it matters

A Mixture-of-Experts model routes every token through a few of its experts, and which ones differs from prompt
to prompt. That makes expert placement a problem as soon as the model is larger than the GPU:

1. **The experts in use should be on the GPU.** An expert that sits in GPU memory is computed at full speed. One
   that has to be fetched from host RAM, or computed on the CPU, costs far more. How fast a model generates is
   therefore decided by whether the experts it actually uses are the ones in GPU memory.
2. **Inference engines split the work by looking back.** Engines such as Strata and Basalt divide a model
   between GPU and CPU so that it runs on hardware that cannot hold it whole. They decide what goes where from
   past routing. A request starts from a fixed profile of the experts that are used most overall. While it
   decodes, the engine counts which experts it routes to and, in rounds, swaps the most-used ones onto the GPU.
   llama.cpp's expert cache does the same with LRU eviction. A new prompt must therefore run a fair number of
   tokens through the model before the GPU holds the experts it needs. When requests are short and change
   often, as in agentic work, the split may never catch up with them.
3. **Some experts do not need to be computed at all.** A ranking of the experts also says which ones a request
   can do without. At the budgets measured here, half or two thirds of the experts are outside the request's
   set at any moment, and a router pick that lands on one of them is skipped instead of computed, except the
   one per token and layer that the rescue rule restores. That saves memory and work, not
   only transfer time.

Prediction turns these into decisions that can be made per request, and renewed while it runs. If the experts
a request is about to use are known ahead of time, an engine can put exactly those on the GPU, leave the rest
in host memory or on the CPU, and skip the ones the request does not need. This proof of concept shows the
mechanism working end to end: the keep-set is computed per request and renewed, the model generates on it, and
it keeps its score.

## The evidence

LiveCodeBench v6, 175 problems, three seeds, run the way Red Hat evaluates the same checkpoint.

![Problems solved per run: all experts, 49%, 34% and 24% of the experts, for all problems and split into trained and held out](docs/img/full_runs.png)

The results split the 175 problems in two:

- **trained** (70 problems): the problem was part of the predictor's training data.
- **held out** (105 problems): the problem was kept out of the training data, on purpose. The predictor's output
  for these is a prediction about a prompt it has never seen.

| problems solved (mean of 3 seeds) | all experts (research code) | predicted experts, 49%, research code | predicted experts, 49%, this repository |
|---|---|---|---|
| **held out** (105 problems the predictor has never seen) | 69.3 (66.0%) | 71.3 (67.9%) | 68.3 (65.1%) |
| trained (70 problems that were part of the training data) | 60.3 (86.2%) | 59.0 (84.3%) | 59.0 (84.3%) |
| all 175 | 129.7 (74.1%) | 130.3 (74.5%) | 127.3 (72.8%) |

The method was measured twice. The research code is the code base it was developed in; this repository is a
rewrite of it for release. Both use the same prediction networks, the same selection steps, the same rescue rule
and the same nudging, on the same checkpoint, budget and seeds. They differ in the serving code around them and
in the benchmark client. The six runs at 49% average 128.8 problems, against 129.7 with all experts.

**A quarter of the experts is enough on this benchmark.** With the budget set to 34% (3,482 experts), the same
three seeds solve 128.7 of 175: 69.7 of the held-out and 59.0 of the trained problems. At 24% (2,458 experts)
they solve 128.3: 70.7 of the held-out and 57.7 of the trained problems. At 24%, 37% of the router's picks are
never computed, against 26% at 34% and 15% at 49%. The score holds, and the first degraded answers appear there
([docs/RESULTS.md](docs/RESULTS.md#a-quarter-of-the-experts-on-all-175-problems-24)). On a 24-problem subset the score stays roughly level
down to a budget of around 29% to 34% and declines below it, steeply under 16% ([docs/RESULTS.md](docs/RESULTS.md#other-budgets-24-problems)).

The differences are inside the seed-to-seed spread of about 8 problems. The score holds on prompts the
predictor has not seen as well as on those it has. [docs/RESULTS.md](docs/RESULTS.md) has every seed and how
the numbers were produced.

## What the benchmark does not show

The benchmark compares the model on its keep-set with the model on all experts. It does not compare ways of
choosing the keep-set: no run used a different one, so how much the per-request prediction contributes is not
measured.

- The keep-set is what is in place at one moment, not everything a request touches. It is renewed while the
  model thinks, and the rescue rule draws on any expert. In one traced request at a 16% budget, 57% of all
  experts were computed at least once
  ([docs/RESULTS.md](docs/RESULTS.md#how-many-experts-one-request-touches)). This has not been measured at 49%
  or 34%.
- LiveCodeBench is one domain. Whether per-request prediction pays off on mixed workloads, where one set of
  experts cannot fit every request, is not measured here.

An indicator, not a test: on 10 problems a keep-set that is the same for every prompt contains almost as many of
the router's picks as the predicted one
([docs/RESULTS.md](docs/RESULTS.md#how-much-of-the-keep-set-is-prediction)).

## What is predicted, and from what

![One request from prompt to answer: prefill on every expert, a predicted keep-set for the reasoning that is refreshed every 1,056 tokens, and another for the answer](docs/img/request_timeline.png)

- **Read:** 16 activations on 8 token positions: the key and value projections of 10
  attention layers (what goes into the KV cache) and the hidden stream entering 6 layers.
- **Predict:** Rankfield (R\*) is a two-tower retrieval network (dual encoder) with an aggregation head that
  predicts a ranking of the model's experts for a request, from most to least needed.
- **Choose how many to keep:** you set the **budget**, the number of experts a request keeps (`--budget`,
  anything from 1 to all 10,240). The top of the ranking up to that number is the request's **keep-set**. A
  smaller budget needs less memory and compute; a larger one stays closer to the full model. The results on
  this page use 5,018 (49%) as the example; it is a setting, not a property of the method.
- **Use:** decode runs on the keep-set. A router pick outside it is dropped, except that a fixed rule restores at
  most one dropped pick per token and layer. In the published runs about 16.5% of the router's picks fall outside the
  keep-set; about 2% are restored and the rest, about 14.5%, are never computed.
- **When:** first at the end of prefill. While the model thinks, the read is repeated every 1,056 tokens and
  the keep-set updated. At `</think>` a third network predicts the keep-set for the answer.

[docs/SELECTION.md](docs/SELECTION.md) follows the prediction through the code, step by step.

## What it makes possible

If the experts a request is about to use are known in advance, the rest do not have to be in GPU memory while
it decodes. This repository uses that to serve **Qwen3.6-35B-A3B** (NVFP4, 35B parameters, 256 experts per
layer) on a GPU smaller than the model, without changing the model's weights. The measurements here are on
**one 16 GB GPU**; the experts alone are 16.9 GiB.

1. **Prefill runs dense.** Experts that are not in VRAM are streamed in from pinned host RAM, layer by layer.
2. **The prediction is made**, and the experts it names are loaded. Each renewal loads only what it adds.
3. **Decode runs on the predicted experts**, three requests at a time. When their contexts outgrow the shared KV
   cache, one request is paused: its state moves to host RAM and comes back byte for byte, without recomputation.

**16 GB is the benchmarked setup, not a limit.** How many experts sit in GPU memory is a parameter
(`--gpu-experts`). On a smaller card the GPU holds fewer of them, and more of the experts a request uses are
read from host RAM or computed on the CPU, which is slower but works the same way
([docs/MEMORY.md](docs/MEMORY.md) has both memory budgets;
[docs/RUNNING.md](docs/RUNNING.md#cards-with-16-12-and-8-gb) has the commands for 16, 12 and 8 GB).

| setup (no MTP) | requests at once | up to, tokens per second | start with |
|---|---|---|---|
| 16 GB, 64k context | 3 | 215 aggregate | `--profile code-16gb-fast` |
| 16 GB, 64k context | 1 | 104 | `--profile code -- --max-num-seqs 1` |
| 12 GB, 64k context (simulated on the same GPU) | 1 | 75 | `--profile code-12gb` |
| 8 GB, 32k context (simulated on the same GPU) | 1 | 49 | `--profile code-8gb` |
| 8 GB RTX 3070 Ti, 4-bit integer weights (Q4INT), 64k context | 2 | 119 aggregate | `--profile code-8gb-q4int-fp8` |
| the same card | 1 | 89 | `--profile code-8gb-q4int-fp8` |

Measured on one boot each, on a desktop with an Intel Core i7-9700K (8 cores, no hyper-threading), Intel Z390
chipset, 96 GB of DDR4-2666 memory (dual channel), RTX 5070 Ti on a PCIe 3.0 x8 link. The RTX 3070 Ti figures are from a second
desktop (Intel Core i5-6400, 4 cores, 32 GB of DDR4-2133, PCIe 3.0 x4), three boots, on short prompts
([docs/Q4INT-RUNNING.md](docs/Q4INT-RUNNING.md)). The 12 GB, 8 GB and three-request figures use the CPU for
the experts that do not fit in GPU memory, a setting whose speed is measured and whose benchmark score is not
yet; the appendix of [docs/RESULTS.md](docs/RESULTS.md#appendix-speed-with-the-benchmarked-setting) has both settings
side by side.

**This is not an optimisation project.** Its purpose is to show that a model can run on a set of experts chosen
per request before decoding. The speeds above are without the model's multi-token prediction (MTP) and with the simplest
placement of experts between GPU memory and host RAM; both leave a lot of speed on the table.

It runs on stock vLLM 0.27.1 through a plugin; vLLM itself is not patched, and clients see a normal
OpenAI-compatible server. [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) has the full picture.

## What you need

- Linux x86-64 and an NVIDIA **SM120** GPU (RTX 50-series), with a CUDA 13 driver and toolkit. Everything on
  this page is measured on that setup. A second expert backend serves a Q4INT checkpoint of the same model on
  older cards (compute capability 8.0 and newer); it is implemented and has its own gates, and its benchmark is
  not part of the results here ([docs/Q4INT-RUNNING.md](docs/Q4INT-RUNNING.md)). The default
  profile is sized for 16 GB (developed on an RTX 5070 Ti); for a smaller card use `--profile code-12gb` or `--profile code-8gb` ([measured for a 12 GB budget](docs/MEMORY.md#a-12-gb-card-simulated)).
- Host RAM: 27 GiB free per server, so a 32 GB machine for one server (the whole 17 GiB expert store is pinned;
  measured peak 26.6 GiB with three requests and 21.6 GiB with one, [docs/MEMORY.md](docs/MEMORY.md)), and at
  least 3 CPU cores per server.
- About 90 GB of disk while installing and 67 GB afterwards, NVMe preferred: 24 GB of checkpoint, 18 GB of expert
  store, 22 GB more while the store is built, and 25 GB of Python environments and caches. All of it goes under `~/.apareto` (`APARETO_HOME`); the repository itself
  holds only the code and the R\* bundles.

## Quick start

```bash
bash setup/install.sh                      # venv + plugin + checkpoint + expert stores (add --with-runners)
python3 scripts/serve.py --profile code    # OpenAI-compatible server on 127.0.0.1:8000, model "qwen3.6-35b"
```

The R\* bundles are in `artifacts/` (410 MB); see [docs/INSTALL.md](docs/INSTALL.md#r-bundles).

## Run the benchmark

```bash
DEVICES="0 1" bash runners/lcb/run_all.sh   # LiveCodeBench v6: lighteval 6f0f351, Red Hat's config, seeds 42/1234/4158
```

Details in [docs/RUNNING.md](docs/RUNNING.md#livecodebench-v6).

## Serving profile and parameters

The `code` profile ([config/profiles.json](config/profiles.json)) sets a 65,737-token context, a 5,018-seat
keep-set, 5,256 expert slots on the GPU, three requests decoding at once, the rescue rule and nudging
(text written into long reasoning to make the model finish it; at 60,000 tokens the hard nudge writes `</think>`). Every one of these is a startup parameter: `python3 scripts/serve.py --profile code -- --budget 4608`
serves a smaller keep-set, `--budget 10240` the unmasked model ([docs/RUNNING.md](docs/RUNNING.md#parameters)).

The same file has three variants of it that change only memory sizes and where experts outside GPU memory are
computed: `code-16gb-fast`, `code-12gb` and `code-8gb`
([docs/RUNNING.md](docs/RUNNING.md#cards-with-16-12-and-8-gb)). The LiveCodeBench score was measured with `code`.

## Results

Quality, speed and memory are reported in [docs/RESULTS.md](docs/RESULTS.md). Each figure is labeled measured
(with its number of boots), predicted or assumed.

The data behind the benchmark tables is in [results/lcb_v6](results/lcb_v6): every run's outcome per problem,
and for this release's runs what the model wrote. `bash runners/lcb/rescore.sh <file>` scores a run again with
lighteval, without a GPU.

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): installation step by step, paths, R\* bundles, troubleshooting
- [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md): phases, selection and refresh, the rescue rule, nudging, memory tiers, the vLLM plugin
- [docs/SELECTION.md](docs/SELECTION.md): how the keep-sets are computed, step by step, with the file and function for each step
- [docs/MEMORY.md](docs/MEMORY.md): GPU memory, host RAM and disk, item by item
- [docs/RUNNING.md](docs/RUNNING.md): the server and its parameters, the benchmark runner, and the outputs
- [docs/RESULTS.md](docs/RESULTS.md): what is measured, how, and the numbers
- [docs/FEATURES.md](docs/FEATURES.md): the features around the method: nudging, KV-cache offloading, platform support, verification and benchmark tools
- [docs/FLIP24.md](docs/FLIP24.md): the 24-problem subset of the budget study, and what it can and cannot show
- [docs/LIMITS.md](docs/LIMITS.md): what this PoC does not do
- [docs/Q4INT-RUNNING.md](docs/Q4INT-RUNNING.md): running without NVFP4, on a Q4INT checkpoint and a GPU of compute capability 8.0+ (measured on an 8 GB RTX 3070 Ti): design choices, memory, verification, results
- [AGENTS.md](AGENTS.md): rules for working on the code

## License

Source-available, for noncommercial use: the [PolyForm Strict License 1.0.0](LICENSE.md). You may run and study
the software for noncommercial purposes; distributing it, changing it, or building other software from it is not
permitted. The methods it implements are patent pending. Copyright (c) 2026 apareto.eu; for any other use,
contact apareto.eu.

Third-party material keeps its own license ([NOTICE.md](NOTICE.md)). The model weights are under their own
license (see the [model card](https://huggingface.co/RedHatAI/Qwen3.6-35B-A3B-NVFP4)).
