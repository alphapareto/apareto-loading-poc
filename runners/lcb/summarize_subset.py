#!/usr/bin/env python3
"""Summarize subset runs at several budgets: problems solved per run, and mean and spread per budget.

    ~/.apareto/venv-lcb/bin/python runners/lcb/summarize_subset.py ~/.apareto/results/lcb/lcb_flip24_b*

Each argument is a run directory written by runners/lcb/run_subset.sh (run it with the harness's Python: it reads
lighteval's details). Per run: problems solved, split into trained and held out (runners/lcb/trained_problems.json),
and the share of the router's picks that were computed, from the server's own records. Per budget: mean and standard
deviation over its runs. The outcomes are lighteval's; nothing is re-scored here.

    --problems runners/lcb/flip24.json    the list the runs used (the default)
    --json                                the rows as JSON instead of the tables
"""
import argparse
import glob
import json
from pathlib import Path
import re
import statistics
import sys

import datasets
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
from server_stats import summarize as server_summary  # noqa: E402
from apareto_loader import paths  # noqa: E402

SEATS = 10240


def problem_ids():
    """question_content -> question_id of the 175 v6 problems, from the harness's dataset cache."""
    pattern = str(paths.home() / 'cache/huggingface/datasets/lighteval___code_generation_lite/v6/**'
                  '/code_generation_lite-test.arrow')
    found = glob.glob(pattern, recursive=True)
    if not found:
        sys.exit(f'LiveCodeBench v6 is not in the dataset cache ({pattern}); run a benchmark first')
    return {row['question_content']: row['question_id'] for row in datasets.Dataset.from_file(found[0])}


def outcomes(run, by_content):
    """question_id -> 1.0 or 0.0 for every problem of one run."""
    details = pd.read_parquet(sorted(glob.glob(f'{run}/details/**/*.parquet', recursive=True))[-1])
    passed = {}
    for _, item in details.iterrows():
        query = item['doc']['query']
        ids = [qid for content, qid in by_content.items() if f'Question: {content}\n\n' in query]
        if len(ids) != 1:
            raise KeyError(f'{run}: a prompt matches {len(ids)} v6 problems')
        passed[ids[0]] = float(next(v for k, v in item['metric'].items() if 'pass@1' in k))
    return passed


def spread(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--problems', default=str(Path(__file__).with_name('flip24.json')))
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    listed = json.load(open(args.problems))['question_ids']
    trained = set(json.load(open(Path(__file__).with_name('trained_problems.json')))['trained'])
    by_content = problem_ids()

    rows = []
    for run in (Path(r.rstrip('/')) for r in args.runs):
        passed = outcomes(run, by_content)
        if set(passed) != set(listed):
            sys.exit(f'{run.name}: its {len(passed)} problems are not the {len(listed)} of {args.problems}')
        prefix = run.parent.parent / f'{run.name}_server'
        record = json.load(open(f'{prefix}_results.json'))
        rescue = server_summary(str(prefix))['rescue']
        seed = re.search(r'_s(\d+)_', run.name)
        rows.append({'run': run.name, 'budget': record['expert']['budget'], 'seed': int(seed.group(1)) if seed else None,
                     'solved': sum(passed.values()),
                     'solved_trained': sum(v for q, v in passed.items() if q in trained),
                     'solved_held_out': sum(v for q, v in passed.items() if q not in trained),
                     'picks_computed': 1.0 - rescue['share_of_picks']['dropped'] if rescue else None,
                     'per_problem': passed})
    rows.sort(key=lambda r: (r['budget'], r['seed'] or 0))
    if args.json:
        print(json.dumps(rows, indent=1))
        return

    n_trained = sum(q in trained for q in listed)
    print('| run | budget | seed | solved | trained | held out | picks computed |\n|---|---|---|---|---|---|---|')
    for r in rows:
        picks = f"{100 * r['picks_computed']:.1f}%" if r['picks_computed'] is not None else 'n/a'
        print(f"| {r['run']} | {r['budget']:,} | {r['seed']} | {r['solved']:.0f} | {r['solved_trained']:.0f} | "
              f"{r['solved_held_out']:.0f} | {picks} |")
    print(f'\n| budget | runs | picks computed | solved, all {len(listed)} | solved, trained ({n_trained}) | '
          f'solved, held out ({len(listed) - n_trained}) |\n|---|---|---|---|---|---|')
    for budget in sorted({r['budget'] for r in rows}):
        group = [r for r in rows if r['budget'] == budget]
        cells = ['%.1f ± %.1f' % spread([r[k] for r in group]) for k in ('solved', 'solved_trained', 'solved_held_out')]
        picks = [r['picks_computed'] for r in group if r['picks_computed'] is not None]
        share = f'{100 * statistics.mean(picks):.1f}%' if picks else 'n/a'
        print(f'| {100 * budget / SEATS:.0f}% ({budget:,}) | {len(group)} | {share} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
