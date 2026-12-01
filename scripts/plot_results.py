#!/usr/bin/env python3
"""Draw the figures of the documentation from the data in results/ (needs matplotlib; nothing else in the
repository does).

    python3 scripts/plot_results.py [name ...] [--out docs/img]

Names (default: all): request_timeline, rescue_rule, pick_fate, coverage, full_runs, flip24_histogram, budget_study,
budget_curve, memory_budget, pause_resume, nudging_ladder, vllm_integration, output_length.
The graphs read results/lcb_v6/outcomes.csv, results/lcb_v6/runs.json and results/coverage_nvfp4; nudging_ladder reads
config/ladder.json; memory_budget holds the figures of docs/MEMORY.md; the drawings (request_timeline, rescue_rule,
pause_resume, vllm_integration) are schematic and read nothing.
"""
import argparse
import csv
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, NEUTRAL = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#c3c2b7'
SEATS = 10240
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 10.5,
    'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2, 'axes.edgecolor': AXIS,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'lines.linewidth': 2, 'lines.solid_capstyle': 'round'})


def outcomes():
    return list(csv.DictReader(open(os.path.join(ROOT, 'results', 'lcb_v6', 'outcomes.csv'))))


def subset_runs():
    runs = json.load(open(os.path.join(ROOT, 'results', 'lcb_v6', 'runs.json')))['runs']
    # the budget study: the NVFP4 runs on SM120 (runs of another backend carry a 'backend' field and are not part of it)
    return [r for r in runs if r['problems'] == 'flip24' and r.get('backend', 'nvfp4') == 'nvfp4']


def by_budget(runs):
    return {b: [r for r in runs if r['budget'] == b] for b in sorted({r['budget'] for r in runs})}


def percent(budget):
    return 100 * budget / SEATS


def box(ax, x, y, w, h, color, text=None, ink='#ffffff', alpha=1.0, size=10.0, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.25', linewidth=0,
                                facecolor=color, alpha=alpha))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=ink, fontsize=size, fontweight=weight)


def request_timeline(path):
    fig, ax = plt.subplots(figsize=(12.5, 5.3))
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 11.4); ax.axis('off')
    p0, t0, a0, end = 2, 17, 78, 98
    ax.text(p0, 10.8, 'One request, from prompt to answer', fontsize=13, fontweight='bold')
    ax.text(p0, 9.45, 'tokens', color=INK2, fontsize=9.5)
    box(ax, p0, 8.2, t0 - p0 - 0.4, 1.0, '#dedcd3', 'prompt', INK)
    box(ax, t0, 8.2, a0 - t0 - 0.4, 1.0, '#dedcd3', 'reasoning (thinking tokens)', INK)
    box(ax, a0, 8.2, end - a0, 1.0, '#dedcd3', 'answer', INK)
    base, full, keep = 2.6, 4.2, 2.05
    box(ax, p0, base, t0 - p0 - 0.4, full, NEUTRAL, 'all 10,240\nexperts', INK)
    ax.add_patch(Rectangle((t0, base), end - t0, full, fill=False, edgecolor=AXIS, linewidth=1, linestyle=(0, (4, 3))))
    ax.text((t0 + end) / 2, base + keep + (full - keep) / 2,
            'outside the keep-set: a router pick here is dropped, except one rescued pick per token and layer',
            ha='center', va='center', color=INK2, fontsize=9.5)
    edges = np.linspace(t0, a0 - 0.4, 7)
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        box(ax, left, base, right - left - 0.35, keep, BLUE, 'keep-set' if i == 0 else None, size=9.5)
    box(ax, a0, base, end - a0, keep, ORANGE, 'answer keep-set', size=9.5)
    notes = ((t0 - 0.2, 'end of the prompt:\nR* reads the last 8 positions\nand predicts the first keep-set', 'left'),
             (float(edges[3]) - 0.2, 'every 1,056 thinking tokens:\nR* reads the current state\nand updates the keep-set', 'center'),
             (a0 - 0.2, 'at </think>:\nR* reads again and predicts\nthe keep-set of the answer', 'right'))
    for x, text, align in notes:
        ax.annotate('', xy=(x, base - 0.05), xytext=(x, base - 0.95), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 1.3})
        ax.text(x, base - 1.1, text, ha=align, va='top', fontsize=9.5, color=INK)
    for x in edges[1:-1]:
        ax.plot([x - 0.2, x - 0.2], [base - 0.3, base - 0.05], color=INK, lw=1)
    ax.text(p0, base + full + 0.3, 'prefill: every expert', color=INK2, fontsize=9.5)
    ax.text(t0, base + full + 0.3, 'decode: only the keep-set, here a budget of 5,018 of the 10,240 experts (49%)', color=INK2, fontsize=9.5)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def rescue_rule(path):
    weights = [0.30, 0.22, 0.15, 0.11, 0.08, 0.06, 0.05, 0.03]
    fate = ['kept', 'rescued', 'kept', 'kept', 'dropped', 'kept', 'dropped', 'dropped']
    colors = {'kept': BLUE, 'rescued': ORANGE, 'dropped': NEUTRAL}
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    for i, (w, f) in enumerate(zip(weights, fate)):
        ax.bar(i, w, width=0.56, color=colors[f], linewidth=0)
        ax.text(i, w + 0.008, f'{w:.2f}', ha='center', va='bottom', fontsize=9.5, color=INK2)
        ax.text(i, -0.012, f'pick {i + 1}', ha='center', va='top', fontsize=9.5, color=INK2)
        ax.text(i, -0.036, 'in the\nkeep-set' if f == 'kept' else 'outside', ha='center', va='top', fontsize=9, color=INK2)
        ax.text(i, -0.085, {'kept': 'computed', 'rescued': 'rescued:\ncomputed', 'dropped': 'dropped'}[f], ha='center',
                va='top', fontsize=9.5, color=INK, fontweight='bold' if f == 'rescued' else 'normal')
    ax.set_xticks([])
    ax.set_ylim(0, 0.36); ax.set_yticks([0, 0.1, 0.2, 0.3]); ax.set_ylabel('routing weight')
    ax.set_title("One token at one layer: the router's 8 picks", pad=44)
    ax.text(0, 1.035, 'A pick outside the keep-set is dropped. Of the dropped picks, the one with the highest score is '
            'computed anyway,\nif the score passes the threshold: at most one per token and layer.', transform=ax.transAxes,
            fontsize=9.5, color=INK2, va='bottom')
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=colors[k]) for k in ('kept', 'rescued', 'dropped')],
              labels=['kept: in the keep-set', 'rescued', 'dropped: not computed'], loc='upper right')
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def pick_fate(path):
    groups = by_budget(subset_runs())
    budgets = list(groups)
    mean = lambda b, key: 100 * statistics.mean(r[key] for r in groups[b])
    inside = [100 - mean(b, 'picks_outside_keep_set') for b in budgets]
    rescued = [mean(b, 'picks_rescued') for b in budgets]
    dropped = [mean(b, 'picks_dropped') for b in budgets]
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    x = np.arange(len(budgets)); width = 0.46
    ax.bar(x, inside, width, color=BLUE, label='inside the keep-set: computed', edgecolor=SURFACE, linewidth=1.5)
    ax.bar(x, rescued, width, bottom=inside, color=ORANGE, label='outside, rescued: computed', edgecolor=SURFACE, linewidth=1.5)
    ax.bar(x, dropped, width, bottom=np.add(inside, rescued), color=NEUTRAL, label='outside, dropped: not computed',
           edgecolor=SURFACE, linewidth=1.5)
    for i in (0, len(budgets) - 1):
        ax.text(x[i], inside[i] / 2, f'{inside[i]:.0f}%', ha='center', va='center', color='#ffffff', fontsize=9.5)
        ax.text(x[i], inside[i] + rescued[i] + dropped[i] / 2, f'{dropped[i]:.0f}%', ha='center', va='center', color=INK, fontsize=9.5)
        side = -1 if i == 0 else 1
        ax.text(x[i] + side * (width / 2 + 0.12), inside[i] + rescued[i] / 2, f'{rescued[i]:.1f}% rescued', va='center',
                ha='right' if i == 0 else 'left', fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([f'{percent(b):.0f}%' for b in budgets]); ax.set_xlim(-1.7, len(budgets) + 0.7)
    ax.set_xlabel('budget: experts in the keep-set, of 10,240'); ax.set_ylabel("share of the router's picks")
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25)); ax.set_yticklabels([f'{v}%' for v in range(0, 101, 25)])
    ax.set_title("What happens to the router's picks at each budget", pad=40)
    ax.text(0, 1.085, f'24 LiveCodeBench v6 problems, mean of the runs at each budget ({len(subset_runs())} runs)',
            transform=ax.transAxes, fontsize=9.5, color=INK2, va='bottom')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9, handlelength=1.2, columnspacing=1.4)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def coverage(path):
    from keepset_coverage import share, upper_bound
    from rstar_emit import ART, Selector
    directory = os.path.join(ROOT, 'results', 'coverage_nvfp4')
    problems = json.load(open(os.path.join(directory, 'problems.json')))['problems']
    think, midrun = Selector(os.path.join(ART, 'code', 'think')), Selector(os.path.join(ART, 'code', 'midrun'))
    data = [np.load(os.path.join(directory, p['file'])) for p in problems]
    features = np.stack([d['features'].astype(np.float64) for d in data])
    picks = [d['picks'].astype(np.int64) for d in data]; weights = [d['weights'].astype(np.float64) for d in data]
    static = think.fuse(*think.retrieve(think.embed(features)))
    blended = 0.5 * static + 0.5 * midrun.fuse(*midrun.retrieve(midrun.embed(features)))
    budgets = [410, 819, 1229, 1638, 2048, 2458, 2970, 3482, 4301, 5018, 5734, 6451]
    series = {k: [] for k in 'ASBCD'}
    for b in budgets:
        own, served, fixed = think.cut(static, b), midrun.cut(blended, b), think.cut(think.prior[None], b)[0]
        rows = {k: [] for k in 'ASBCD'}
        for i in range(len(problems)):
            rows['A'].append(share(own[i], picks[i], weights[i])[0]); rows['S'].append(share(served[i], picks[i], weights[i])[0])
            rows['B'].append(share(fixed, picks[i], weights[i])[0])
            rows['C'].append(share(own[(i + 1) % len(problems)], picks[i], weights[i])[0])
            rows['D'].append(share(upper_bound(picks[i], think.quota(b), think.E), picks[i], weights[i])[0])
        for k in series:
            series[k].append(float(np.mean(rows[k])))
    x = [percent(b) for b in budgets]
    names = {'D': ('best possible keep-set for the request', INK2), 'S': ('served keep-set', ORANGE),
             'A': ('predicted from the prompt', BLUE), 'B': ('fixed: the same for every prompt', AQUA),
             'C': ("another problem's prediction", YELLOW)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={'width_ratios': [1.35, 1], 'wspace': 0.22})
    for k in 'DSABC':
        left.plot(x, series[k], color=names[k][1], marker='o', markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=names[k][0])
    left.set_title("Share of the router's picks inside a keep-set", pad=12)
    left.set_xlabel('budget: experts in the keep-set, of 10,240'); left.set_ylabel('picks inside the keep-set')
    left.set_ylim(0, 100); left.set_yticks(range(0, 101, 25)); left.set_yticklabels([f'{v}%' for v in range(0, 101, 25)])
    left.set_xticks([4, 16, 24, 34, 49, 63]); left.set_xticklabels(['4%', '16%', '24%', '34%', '49%', '63%'])
    left.legend(loc='lower right', fontsize=9)
    for k in 'SAC':
        gain = np.subtract(series[k], series['B'])
        right.plot(x, gain, color=names[k][1], marker='o', markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2)
        right.text(x[-1] + 1.5, gain[-1], names[k][0], va='center', fontsize=9, color=INK2, clip_on=False)
    right.plot([x[0], x[-1]], [0, 0], color=AQUA, lw=2); right.text(x[-1] + 1.5, 0, names['B'][0], va='center', fontsize=9, color=INK2, clip_on=False)
    best = np.subtract(series['D'], series['B'])
    right.set_title('The same, as points above the fixed keep-set', pad=12)
    right.text(0, -0.2, f'For scale: the best possible keep-set is {best.min():.0f} to {best.max():.0f} points above the fixed one.',
               transform=right.transAxes, fontsize=9, color=INK2, va='top')
    right.set_xlabel('budget'); right.set_ylabel('points of picks')
    right.set_xticks([4, 16, 34, 49, 63]); right.set_xticklabels(['4%', '16%', '34%', '49%', '63%'])
    right.set_xlim(0, 65)
    fig.suptitle(f'{len(problems)} LiveCodeBench v6 problems, 999 generated tokens each, router picks recorded with every expert available',
                 fontsize=9.5, color=INK2, x=0.01, ha='left', y=1.0)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def full_runs(path):
    rows = outcomes()
    configs = (('research_dense', 'all experts\nresearch\ncode'), ('research_b5018', '49%\nresearch\ncode'),
               ('b5018', '49%\nthis\nrelease'), ('b3482', '34%\nthis\nrelease'), ('b2458', '24%\nthis\nrelease'))
    groups = (('all 175 problems', lambda _: True), ('trained (70)', lambda r: r['group'] == 'trained'),
              ('held out (105)', lambda r: r['group'] == 'held_out'))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    for ax, (title, keep) in zip(axes, groups):
        chosen = [r for r in rows if keep(r)]
        for i, (prefix, _) in enumerate(configs):
            scores = [sum(int(r[f'{prefix}_s{seed}']) for r in chosen) for seed in (42, 1234, 4158)]
            ax.scatter([i - 0.13, i, i + 0.13], scores, s=64, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                       label='one run (seeds 42, 1234, 4158)' if i == 0 else None)
            mean = statistics.mean(scores)
            ax.plot([i - 0.3, i + 0.3], [mean, mean], color=INK, lw=2, zorder=2, label='mean of the three (the number at the top)' if i == 0 else None)
            ax.text(i, 0.99, f'{mean:.1f}', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10, color=INK, fontweight='bold')
        low, high = ax.get_ylim(); ax.set_ylim(low - 3, high + 4)
        ax.set_xlim(-0.6, len(configs) - 0.4); ax.set_xticks(range(len(configs))); ax.set_xticklabels([c[1] for c in configs], fontsize=9)
        ax.tick_params(axis='x', length=0); ax.set_title(title, pad=10)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    axes[0].set_ylabel('problems solved'); axes[0].legend(loc='lower left', fontsize=9)
    fig.suptitle('LiveCodeBench v6: problems solved per run. The vertical axes do not start at zero.',
                 fontsize=9.5, color=INK2, x=0.01, ha='left', y=1.0)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def flip24_histogram(path):
    rows = outcomes()
    full = [c for c in rows[0] if c.startswith(('research_dense', 'research_b5018', 'b5018_s', 'b3482_s'))]
    counts = {True: [0] * (len(full) + 1), False: [0] * (len(full) + 1)}
    for r in rows:
        counts[r['flip24'] == '1'][sum(int(r[c]) for c in full)] += 1
    x = np.arange(len(full) + 1)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.bar(x, counts[False], 0.5, color=NEUTRAL, label=f'the other {sum(counts[False])} problems', edgecolor=SURFACE, linewidth=1.5)
    ax.bar(x, counts[True], 0.5, bottom=counts[False], color=BLUE, label=f'the {sum(counts[True])} of the subset', edgecolor=SURFACE, linewidth=1.5)
    for i in (0, len(full)):
        ax.text(i, counts[False][i] + counts[True][i] + 1.5, str(counts[False][i] + counts[True][i]), ha='center', fontsize=9.5, color=INK)
    ax.set_xticks(x); ax.set_xlabel(f'number of the {len(full)} full runs that solved the problem')
    ax.set_ylabel('problems'); ax.set_ylim(0, 104); ax.set_title('Most problems have the same outcome in every run', pad=26)
    ax.text(0, 1.035, f'175 LiveCodeBench v6 problems in {len(full)} runs: all experts, 49% and 34%, three seeds each, two code bases',
            transform=ax.transAxes, fontsize=9.5, color=INK2, va='bottom')
    ax.legend(loc='upper center')
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def exponential_fit(xs, ys):
    """Least-squares y = level x (1 - exp(-x / scale)): the scale on a grid, the level in closed form."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    best = None
    for scale in np.geomspace(1, 500, 2000):
        basis = 1 - np.exp(-xs / scale)
        level = float(basis @ ys / (basis @ basis))
        error = float(((level * basis - ys) ** 2).sum())
        if best is None or error < best[0]:
            best = (error, level, scale)
    return best[1:]


def logarithm_fit(xs, ys):
    """Least-squares y = a + b ln x."""
    b, a = np.polyfit(np.log(np.asarray(xs, float)), np.asarray(ys, float), 1)
    return a, b


BUDGET_PANELS = ((lambda r: percent(r['budget']), 'Solved against the budget', 'budget: experts in the keep-set, of 10,240'),
                 (lambda r: 100 * (1 - r['picks_dropped']), "Solved against the router's picks computed",
                  'router picks computed (inside the keep-set or rescued)'))


def budget_panel(ax, runs, value, title, xlabel):
    """One panel of the budget study: single runs, seed means, and the two fitted shapes per group."""
    groups = by_budget(runs)
    series = (('solved', 'all 24', INK), ('solved_trained', 'trained (13)', BLUE), ('solved_held_out', 'held out (11)', ORANGE))
    px = [value(r) for r in runs]
    centers = [statistics.mean(value(r) for r in groups[b]) for b in groups]
    grid = np.linspace(min(px), max(px), 300)
    ax.scatter(px, [r['solved'] for r in runs], s=16, color=MUTED, alpha=0.55, zorder=1, linewidth=0, label='single runs, all 24')
    for key, label, color in series:
        mean = [statistics.mean(r[key] for r in groups[b]) for b in groups]
        spread = [statistics.stdev(r[key] for r in groups[b]) if len(groups[b]) > 1 else 0 for b in groups]
        ax.errorbar(centers, mean, yerr=spread, color=color, marker='o', markersize=6, linestyle='none',
                    markeredgecolor=SURFACE, markeredgewidth=1.2, capsize=3, elinewidth=1.2, label=label, zorder=3)
        py = [r[key] for r in runs]
        level, scale = exponential_fit(px, py); a, b = logarithm_fit(px, py)
        ax.plot(grid, level * (1 - np.exp(-grid / scale)), color=color, lw=1.6, zorder=2,
                label='saturating exponential' if key == 'solved' else None)
        ax.plot(grid, a + b * np.log(grid), color=color, lw=1.4, linestyle=(0, (5, 3)), zorder=2,
                label='logarithm' if key == 'solved' else None)
    labels, low_row = [], False     # ticks closer than 2.5 points alternate between two rows
    for i, c in enumerate(centers):
        low_row = i > 0 and c - centers[i - 1] < 2.5 and not low_row
        labels.append(('\n' if low_row else '') + f'{c:.0f}%')
    ax.set_xticks(centers); ax.set_xticklabels(labels, fontsize=9.5); ax.set_title(title, pad=10)
    ax.set_xlabel(xlabel); ax.set_ylim(0, 22); ax.set_yticks(range(0, 21, 5))
    ax.legend(loc='upper left', fontsize=9.5, ncol=3, columnspacing=1.6, handlelength=2.4)
    ax.set_ylabel('problems solved (dots: mean of the seeds, bars ±1 sd)')


def budget_study(path):
    runs = subset_runs()
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 11), gridspec_kw={'hspace': 0.32})
    for ax, panel in zip(axes, BUDGET_PANELS):
        budget_panel(ax, runs, *panel)
    fig.suptitle(f'24 LiveCodeBench v6 problems whose outcome varies most between runs; {len(runs)} runs, one boot each.\n'
                 'Two shapes fitted to the single runs of each group (the fitted values are in docs/RESULTS.md)',
                 fontsize=10, color=INK2, x=0.06, ha='left', y=0.955)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def budget_curve(path):
    """The first panel of budget_study on its own."""
    runs = subset_runs()
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    budget_panel(ax, runs, *BUDGET_PANELS[0])
    ax.set_title('Problems solved against the share of experts kept', pad=30)
    ax.text(0, 1.03, f'24 LiveCodeBench v6 problems whose outcome varies most between runs; {len(runs)} runs, one boot each',
            transform=ax.transAxes, fontsize=9.5, color=INK2, va='bottom')
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def memory_budget(path):
    """The `code` profile's memory, item by item (docs/MEMORY.md; host RAM at the highest measured peak)."""
    gpu = [('expert bank\n5,256 slots', 8.66, BLUE, '#ffffff'), ('rest of the model', 4.42, ORANGE, '#ffffff'),
           ('KV cache', 1.30, AQUA, '#ffffff'), ('CUDA', 0.83, YELLOW, INK), ('free', 0.26, NEUTRAL, INK)]
    host = [('pinned copy of all 10,240 experts', 16.91, BLUE, '#ffffff'), ('paused\nKV', 2.74, AQUA, '#ffffff'),
            ('R*', 0.83, MAGENTA, INK), ('Python, vLLM,\nPyTorch, tokenizer', 6.12, YELLOW, INK)]
    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    for y, items in ((1.0, gpu), (0.0, host)):
        left = 0.0
        for name, size, color, ink in items:
            ax.barh(y, size, 0.5, left=left, color=color, edgecolor=SURFACE, linewidth=2)
            if size >= 2.5:
                ax.text(left + size / 2, y, f'{name}\n{size:.2f} GiB', ha='center', va='center', color=ink, fontsize=9)
            else:
                below = name in ('CUDA', 'free')
                ax.text(left + size / 2, y - 0.3 if below else y + 0.3, f'{name} {size:.2f}', ha='left' if name in ('free', 'R*') else 'right',
                        va='top' if below else 'bottom', color=INK2, fontsize=8.5)
            left += size
        if y == 0.0:
            ax.text(left + 0.3, y, f'{left:.2f} GiB', va='center', fontsize=9.5, fontweight='bold')
    ax.axvline(16.91, ymin=0.56, ymax=0.83, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(17.2, 1.0, 'the routed experts alone are 16.91 GiB,\nmore than the card', va='center', fontsize=9, color=INK2)
    ax.set_yticks([1.0, 0.0]); ax.set_yticklabels(['GPU, 16 GB card\n(15.47 GiB addressable)', 'host RAM\n(peak, three requests)'])
    ax.set_xlim(0, 30); ax.set_ylim(-0.42, 1.75); ax.set_xlabel('GiB'); ax.grid(False)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.set_title('Where the memory goes (code profile)', pad=14)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def pause_resume(path):
    """Schematic: three long requests share a KV cache that holds about one of them."""
    cap, rate, done = 66.0, 1.0, 50.0  # thousand tokens; tokens per time unit; length at which a request ends
    # (request, start, [(from, to, state)]), state 'run' or 'pause'; computed by hand from the three numbers above
    lanes = [('A', [(0, 50, 'run')]),
             ('B', [(8, 37, 'run'), (37, 50, 'pause'), (50, 71, 'run')]),
             ('C', [(16, 30, 'run'), (30, 50, 'pause'), (50, 61.5, 'run'), (61.5, 71, 'pause'), (71, 95.5, 'run')])]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.5, 5.6), sharex=True, gridspec_kw={'height_ratios': [1.0, 1.25], 'hspace': 0.16})
    time = np.linspace(0, 96, 961)
    held = []
    for row, (name, spans) in enumerate(lanes):
        y = 2 - row
        tokens = np.zeros_like(time); on_gpu = np.zeros_like(time); length = 0.0
        for a, b, state in spans:
            inside = (time >= a) & (time < b)
            if state == 'run':
                tokens[inside] = length + (time[inside] - a) * rate; on_gpu[inside] = tokens[inside]; length += (b - a) * rate
                top.barh(y, b - a, 0.52, left=a, color=BLUE, edgecolor=SURFACE, linewidth=2)
                top.text((a + b) / 2, y, 'decoding', ha='center', va='center', color='#ffffff', fontsize=9)
            else:
                top.barh(y, b - a, 0.52, left=a, color=SURFACE, edgecolor=ORANGE, linewidth=1.5, hatch='////')
                top.text((a + b) / 2, y, 'paused', ha='center', va='center', color=INK, fontsize=9,
                         bbox={'facecolor': SURFACE, 'edgecolor': 'none', 'pad': 1.5})
        held.append(on_gpu)
    top.set_yticks([2, 1, 0]); top.set_yticklabels(['request A', 'request B', 'request C'])
    top.set_ylim(-0.5, 2.5); top.grid(False); top.tick_params(axis='both', length=0)
    for side in ('left', 'bottom'):
        top.spines[side].set_visible(False)
    top.set_title('Pause and resume: three long requests, one KV cache', pad=30)
    top.text(0, 1.06, 'an example, not a measurement.  A paused request keeps its state in pinned host RAM and continues '
             'from the same token.', transform=top.transAxes, fontsize=9.5, color=INK2, va='bottom')
    bottom.stackplot(time, held, colors=[BLUE, '#7fb0ea', '#bdd6f5'], edgecolor=SURFACE, linewidth=1.2, labels=['A', 'B', 'C'])
    bottom.axhline(cap, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
    bottom.text(96, cap + 1.5, 'KV cache: 66,267 tokens', ha='right', va='bottom', fontsize=9, color=INK2)
    for t in (30, 37, 50, 61.5, 71):
        top.axvline(t, color=AXIS, linewidth=0.9, zorder=0)
        bottom.axvline(t, ymax=cap / 86, color=AXIS, linewidth=0.9, zorder=0)
    for t, text, y in ((30, 'full: C is paused', 80), (37, 'full: B is paused', 73), (50, 'A done: B and C resume', 80),
                       (61.5, 'full: C is paused', 73), (71, 'B done: C resumes', 80)):
        bottom.text(t + 0.5, y, text, fontsize=8.5, color=INK2, va='center', bbox={'facecolor': SURFACE, 'edgecolor': 'none', 'pad': 1.2})
    for label, x, y in (('A', 22, 10), ('B', 26, 31), ('C', 26.5, 49), ('A', 44, 20), ('B', 58, 16), ('C', 58, 43), ('B', 66, 22), ('C', 84, 20)):
        bottom.text(x, y, label, ha='center', va='center', fontsize=9.5, color='#ffffff' if label == 'A' else INK)
    bottom.set_ylim(0, 86); bottom.set_yticks([0, 20, 40, 60]); bottom.set_yticklabels(['0', '20,000', '40,000', '60,000'])
    bottom.set_ylabel('tokens held in the KV cache'); bottom.set_xlabel('time'); bottom.set_xticks([]); bottom.set_xlim(0, 96)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def nudging_ladder(path):
    """The schedule of config/ladder.json: the repetition a soft nudge needs, against the tokens generated."""
    ladder = json.load(open(os.path.join(ROOT, 'config', 'ladder.json')))
    ramp, final, cap = ladder['ramp'], ladder['final']['at_tok'], 64000
    steps = [(tok, bar) for tok, bar, _ in ladder['gates']]
    tok = ramp['start']
    while tok < final:
        steps.append((tok, max(ramp['floor'], ramp['thr0'] - ramp['decay'] * ((tok - ramp['start']) // ramp['per']))))
        tok += ramp['per']
    xs = [t for t, _ in steps] + [final]; ys = [b for _, b in steps] + [steps[-1][1]]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.fill_between(xs, ys, 150, step='post', color=ORANGE, alpha=0.16, linewidth=0)
    ax.step(xs, ys, where='post', color=ORANGE)
    ax.axvspan(final, cap, color=NEUTRAL, alpha=0.35, linewidth=0)
    ax.axvline(final, color=INK, linewidth=2); ax.axvline(cap, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(40400, 138, 'soft nudge: a short phrase is\nwritten into the reasoning', va='center', fontsize=9.5, color=INK)
    ax.text(20000, 75, 'no nudging before 40,000 tokens', ha='center', fontsize=9.5, color=INK2)
    ax.text(49500, 25, 'less repetition than the line: left alone', ha='center', fontsize=9.5, color=INK2)
    phrases = [g[2].strip() for g in ladder['gates']] + [ramp['injection'].strip()]
    for (t, bar), phrase in zip([steps[0], steps[1], steps[2]], phrases):
        ax.text(t + 250, bar + 4, f'"{phrase}"', fontsize=9, color=INK, va='bottom')
    ax.text(final - 400, 104, 'hard nudge at 60,000:\n"Done." and </think>,\nwhatever the repetition', ha='right', va='center', fontsize=9, color=INK)
    ax.text((final + cap) / 2, 75, 'answer', ha='center', va='center', fontsize=9.5, color=INK, rotation=90)
    ax.text(cap + 300, 75, '64,000-token cap', va='center', fontsize=9, color=INK2, rotation=90)
    ax.set_xlim(0, 66500); ax.set_ylim(0, 150); ax.set_yticks([0, 50, 75, 100, 150])
    ax.set_xticks([0, 10000, 20000, 30000, 40000, 45000, 50000, 55000, 60000])
    ax.set_xticklabels(['0', '10,000', '20,000', '30,000', '40,000', '45,000', '50,000', '55,000', '60,000'])
    ax.set_xlabel('tokens the request has generated')
    ax.set_ylabel('repetition n*: longest sequence\nseen 4 times, in tokens')
    ax.set_title('The nudging ladder: the longer the reasoning, the less repetition it takes', pad=12)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def vllm_integration(path):
    """Schematic: stock vLLM's extension points and the component this project plugs into each."""
    columns = [('API server', 'middleware', 'refuses requests the\nserver cannot serve;\nattaches the nudging\nschedule'),
               ('scheduler', 'scheduler', 'pause and resume;\na prefill runs alone'),
               ('GPU worker', 'worker', 'dense prefill, selection,\nrefreshes, the </think>\nswap, decode checks'),
               ('model', 'model', 'MoE layers indexed by\nslot; taps; a keep-set\nmask per request'),
               ('sampling', 'logits processor', 'nudging')]
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')
    ax.text(1, 42, 'Stock vLLM 0.27.1 and what this project plugs into it', fontsize=13, fontweight='bold')
    ax.text(1, 39.2, 'vLLM is installed as a wheel and not modified; every component is registered through its plugin entry point '
            'and selected by a launcher flag.', fontsize=9.5, color=INK2)
    width, gap, x0 = 17.6, 2.0, 1.0
    ax.text(x0, 35.6, 'vLLM, unmodified', fontsize=9.5, color=INK2); ax.text(x0, 24.4, 'this project', fontsize=9.5, color=INK2)
    for i, (stock, name, role) in enumerate(columns):
        x = x0 + i * (width + gap)
        box(ax, x, 29.5, width, 5, '#dedcd3', stock, INK)
        box(ax, x, 10.5, width, 13, BLUE)
        ax.text(x + width / 2, 21.2, name, ha='center', va='center', color='#ffffff', fontsize=10, fontweight='bold')
        ax.text(x + width / 2, 15.6, role, ha='center', va='center', color='#ffffff', fontsize=8.6, linespacing=1.25)
        ax.annotate('', xy=(x + width / 2, 29.3), xytext=(x + width / 2, 23.7), arrowprops={'arrowstyle': '-|>', 'color': INK2, 'linewidth': 1.2})
        if i < len(columns) - 1:
            ax.annotate('', xy=(x + width + gap - 0.2, 32), xytext=(x + width + 0.2, 32), arrowprops={'arrowstyle': '-|>', 'color': MUTED, 'linewidth': 1.2})
    model_x = x0 + 3 * (width + gap)
    box(ax, model_x - 11, 1.0, 18.5, 6, ORANGE, 'MoE kernel: experts from\nGPU slots and host copies', '#ffffff', size=8.6)
    box(ax, model_x + 10, 1.0, 18.5, 6, ORANGE, 'CPU experts:\nthe rescue on the CPU', '#ffffff', size=8.6)
    for x in (model_x + 5.0, model_x + 12.6):
        ax.annotate('', xy=(x - 3.5 if x < model_x + 8 else x + 3.5, 7.2), xytext=(x, 10.3), arrowprops={'arrowstyle': '-|>', 'color': INK2, 'linewidth': 1.2})
    box(ax, x0, 1.0, 37.2, 6, BLUE, None)
    ax.text(x0 + 18.6, 4.0, 'loader, at boot: dense weights from the checkpoint,\nexperts from the stores, the size of the bank',
            ha='center', va='center', fontsize=8.6, color='#ffffff', linespacing=1.25)
    ax.text(model_x + 29.5, 4.0, 'the expert\nbackend', fontsize=8.6, color=INK2, va='center')
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


def output_length(path):
    """Tokens per problem and requests ended by the hard nudge, per budget, on the 24 problems."""
    dense_tokens = 51239  # the dense model on the same 24 problems, mean of three seeds (docs/RESULTS.md)
    groups = by_budget(subset_runs()); budgets = list(groups); x = np.arange(len(budgets))
    panels = [('tokens generated per problem', lambda r: r['generated_tokens'] / r['of'], BLUE),
              ('requests of 24 ended by the hard nudge', lambda r: r['requests_ended_by_hard_nudge'], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={'wspace': 0.24})
    for ax, (title, value, color) in zip(axes, panels):
        means = [statistics.mean(value(r) for r in groups[b]) for b in budgets]
        for i, b in enumerate(budgets):
            ax.scatter([i] * len(groups[b]), [value(r) for r in groups[b]], s=26, color=color, alpha=0.35, linewidth=0, zorder=2)
        ax.plot(x, means, color=color, marker='o', markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([f'{percent(b):.0f}%' for b in budgets], fontsize=8.5)
        ax.set_xlabel('budget: experts in the keep-set, of 10,240'); ax.set_title(title, fontsize=10.5)
    axes[0].axhline(dense_tokens, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
    axes[0].text(len(budgets) - 1, dense_tokens - 500, 'all experts, no nudging', ha='right', va='top', fontsize=9, color=INK2)
    axes[0].set_ylim(44000, 64000); axes[0].set_yticks(range(44000, 64001, 4000))
    axes[0].set_yticklabels([f'{v:,}' for v in range(44000, 64001, 4000)])
    axes[1].set_ylim(0, 24); axes[1].set_yticks(range(0, 25, 4))
    fig.suptitle('Output length against the budget (24 problems)', x=0.125, y=1.04, ha='left', fontsize=11.5, fontweight='bold')
    fig.text(0.125, 0.955, 'line: mean of the runs at each budget; faint dots: single runs.  The left axis does not start at zero.',
             fontsize=9.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.15)


FIGURES = {f.__name__: f for f in (request_timeline, rescue_rule, pick_fate, coverage, full_runs, flip24_histogram, budget_study, budget_curve,
                                   memory_budget, pause_resume, nudging_ladder, vllm_integration, output_length)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', default=list(FIGURES), choices=list(FIGURES) + [[]])
    parser.add_argument('--out', default=os.path.join(ROOT, 'docs', 'img'))
    args = parser.parse_args()
    for name in args.names or FIGURES:
        path = os.path.join(args.out, name + '.png')
        FIGURES[name](path)
        plt.close('all')
        print(path)


if __name__ == '__main__':
    main()
