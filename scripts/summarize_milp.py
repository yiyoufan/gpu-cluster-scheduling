"""Summarize results/milp_runs.csv into a table and two figures.

Usage (repo root):  python scripts/summarize_milp.py
Writes:
    results/milp_summary.csv           per scenario x machines, finest solved slot, continuous time
    figures/milp_capacity_sweep.png    mean completion vs GPUs (continuous time), one panel per scenario
    figures/milp_slot_length.png       effect of slot length on the MILP schedule and on solve time
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results' / 'milp_runs.csv'
# Reference categorical palette, fixed order (slot 1..4); identity also carried by marker + legend.
SERIES = [('cont_MILP_leftshift_s', 'Offline MILP', '#2a78d6', 'o'),
          ('cont_SJF_oracle_s', 'SJF-Oracle', '#eb6834', 's'),
          ('cont_SJF_pred_s', 'SJF-predicted', '#1baf7a', '^'),
          ('cont_FIFO_s', 'FIFO-backfill', '#eda100', 'D')]
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
TITLES = {'trace_higher_load': 'Natural arrivals, higher-load window',
          'trace_lighter': 'Natural arrivals, lighter window',
          'stress_compressed_10x': 'Stress: arrivals compressed 10x'}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def best_slot_rows(runs):
    """For each scenario x machines, the finest slot with a MILP solution."""
    ok = runs.loc[runs.cont_MILP_leftshift_s.notna()]
    return ok.sort_values('slot_min').groupby(['scenario', 'machines'], as_index=False).first()


def summary_table(best):
    t = best[['scenario', 'machines', 'gpus', 'slot_min', 'milp_status', 'milp_gap', 'milp_runtime_s',
              'milp_vars']].copy()
    for col, label, *_ in SERIES:
        t[label + ' (min)'] = best[col] / 60
    t['Offline MILP as timetable (min)'] = best.cont_MILP_timetable_s / 60
    t['MILP vs FIFO (%)'] = 100 * (1 - best.cont_MILP_leftshift_s / best.cont_FIFO_s)
    t['MILP vs SJF-Oracle (%)'] = 100 * (1 - best.cont_MILP_leftshift_s / best.cont_SJF_oracle_s)
    t['SJF-Oracle vs FIFO (%)'] = 100 * (1 - best.cont_SJF_oracle_s / best.cont_FIFO_s)
    return t.sort_values(['scenario', 'machines'])


def capacity_figure(best, path):
    scenarios = [s for s in TITLES if s in set(best.scenario)]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.2 * len(scenarios), 3.6), dpi=200,
                             sharey=False, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, scenario in zip(axes[0], scenarios):
        d = best.loc[best.scenario.eq(scenario)].sort_values('gpus')
        for col, label, color, marker in SERIES:
            ax.plot(d.gpus, d[col] / 60, color=color, marker=marker, markersize=5, linewidth=2,
                    label=label, markeredgecolor=SURFACE, markeredgewidth=1)
        style(ax)
        ax.set_title(TITLES[scenario], fontsize=9, color=INK, loc='left')
        ax.set_xlabel('GPUs (2 per T4 machine)', fontsize=8, color=MUTED)
        ax.set_xticks(d.gpus)
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel('Mean completion time (min)', fontsize=8, color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, 1.02))
    fig.text(.5, -.02, 'Continuous time, true durations. Offline MILP = finest-slot optimized schedule on its planned '
             'machines and in its planned order,\neach task started as soon as it fits; it knows future arrivals '
             '(a reference for what scheduling can achieve).',
             ha='center', fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def slot_figure(runs, path, scenario='trace_higher_load', machines=(1, 2)):
    d = runs.loc[runs.scenario.eq(scenario) & runs.machines.isin(machines) & runs.cont_MILP_leftshift_s.notna()]
    if d.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    colors = {machines[0]: '#2a78d6', machines[-1]: '#eb6834'}
    markers = {machines[0]: 'o', machines[-1]: 's'}
    for m in machines:
        dm = d.loc[d.machines.eq(m)].sort_values('slot_min')
        if dm.empty:
            continue
        lab = f'{m} machine{"s" if m > 1 else ""} ({2 * m} GPUs)'
        ax1.plot(dm.slot_min, dm.cont_MILP_leftshift_s / 60, color=colors[m], marker=markers[m],
                 linewidth=2, markersize=5, label=f'MILP, {lab}', markeredgecolor=SURFACE)
        ax1.axhline(dm.cont_SJF_oracle_s.iloc[0] / 60, color=colors[m], linestyle=':', linewidth=1.5,
                    label=f'SJF-Oracle, {lab}')
        ax2.plot(dm.slot_min, dm.milp_runtime_s, color=colors[m], marker=markers[m], linewidth=2,
                 markersize=5, label=lab, markeredgecolor=SURFACE)
        capped = dm.loc[dm.milp_status.ne('optimal')]
        ax2.scatter(capped.slot_min, capped.milp_runtime_s, s=60, facecolor=SURFACE, edgecolor=colors[m],
                    linewidth=1.5, zorder=3)
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xlabel('Slot length (min)', fontsize=8, color=MUTED)
        ax.set_xticks(sorted(d.slot_min.unique()))
        ax.legend(frameon=False, fontsize=7)
    ax1.set_ylim(bottom=0)
    ax1.set_title('MILP schedule, continuous-time mean completion (min)', fontsize=9, color=INK, loc='left')
    ax2.set_yscale('log')
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_title('Gurobi solve time (s, log scale)', fontsize=9, color=INK, loc='left')
    fig.text(.5, -.03, f'{TITLES[scenario]}. Dotted: SJF-Oracle in continuous time. Hollow markers: '
             'stopped at the time limit (best schedule found so far is used).', ha='center', fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def main():
    import sys
    runs = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else RUNS)
    best = best_slot_rows(runs)
    table = summary_table(best)
    table.round(3).to_csv(ROOT / 'results' / 'milp_summary.csv', index=False)
    (ROOT / 'figures').mkdir(exist_ok=True)
    capacity_figure(best, ROOT / 'figures' / 'milp_capacity_sweep.png')
    slot_figure(runs, ROOT / 'figures' / 'milp_slot_length.png')
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(table.round(1).to_string(index=False))
    print('\nrun status counts:', runs.milp_status.value_counts().to_dict())


if __name__ == '__main__':
    main()
