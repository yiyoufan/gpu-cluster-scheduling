"""Summarize results/rolling_runs.csv: how much of the offline MILP's gain an online scheduler keeps.

Usage (repo root):  python scripts/summarize_rolling.py
Writes:
    results/rolling_summary.csv     per scenario x machines at the finest slot, minutes
    figures/rolling_horizon.png     congested cases: FIFO, SJF-Oracle, rolling horizon, offline MILP
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
# Same entity colors as figures/milp_capacity_sweep.png; the online MILP takes a darker step of the
# MILP blue (checked against the others under simulated protan/deutan/tritan vision).
SERIES = [('FIFO (min)', 'FIFO-backfill', '#eda100', 'D'),
          ('SJF-Oracle (min)', 'SJF-Oracle', '#eb6834', 's'),
          ('Rolling-horizon MILP (min)', 'Rolling-horizon MILP (online)', '#104281', 'P'),
          ('Offline MILP (min)', 'Offline MILP (knows future arrivals)', '#2a78d6', 'o')]
TITLES = {'trace_higher_load': 'Natural arrivals, higher load',
          'trace_lighter': 'Natural arrivals, lighter load',
          'stress_compressed_10x': 'Arrivals compressed 10x'}


def summary_table(runs):
    best = runs.sort_values('slot_min').groupby(['scenario', 'machines'], as_index=False).first()
    t = best[['scenario', 'machines', 'gpus', 'slot_min', 'epochs', 'rh_solve_max_s',
              'rh_epochs_time_limited', 'rh_max_queue']].copy()
    t['FIFO (min)'] = best.cont_FIFO_s / 60
    t['SJF-Oracle (min)'] = best.cont_SJF_oracle_s / 60
    t['SJF-predicted (min)'] = best.cont_SJF_pred_s / 60
    t['Rolling-horizon MILP (min)'] = best.cont_RH_s / 60
    t['Offline MILP (min)'] = best.cont_MILP_offline_s / 60
    t['RH vs SJF-Oracle (%)'] = 100 * (1 - best.cont_RH_s / best.cont_SJF_oracle_s)
    t['Offline vs SJF-Oracle (%)'] = 100 * (1 - best.cont_MILP_offline_s / best.cont_SJF_oracle_s)
    offline_gain = best.cont_SJF_oracle_s - best.cont_MILP_offline_s
    t['Share of offline gain kept online (%)'] = (100 * (best.cont_SJF_oracle_s - best.cont_RH_s)
                                                  / offline_gain).where(offline_gain > .05 * best.cont_SJF_oracle_s)
    return t.sort_values(['scenario', 'machines'])


def figure(table, path):
    """Dot plot, one row per congested case: change in mean completion vs SJF-Oracle (%)."""
    d = table.loc[table['Share of offline gain kept online (%)'].notna()]
    d = d.assign(order=d.scenario.map(list(TITLES).index)).sort_values(['order', 'machines'], ascending=False)
    rel = {col: 100 * (d[col] / d['SJF-Oracle (min)'] - 1) for col, *_ in SERIES}
    lo = pd.concat(rel, axis=1).min(axis=1)
    hi = pd.concat(rel, axis=1).max(axis=1)
    fig, ax = plt.subplots(figsize=(8.4, .55 * len(d) + 1.1), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    y = list(range(len(d)))
    ax.hlines(y, lo, hi, color=GRID, linewidth=2, zorder=1)
    ax.axvline(0, color=MUTED, linewidth=.8, zorder=1)
    for col, label, color, marker in SERIES:
        ax.scatter(rel[col], y, s=64, color=color, marker=marker, label=label, zorder=3,
                   edgecolor=SURFACE, linewidth=1.2)
    for yi, (_, r) in zip(y, d.iterrows()):
        share = r['Share of offline gain kept online (%)']
        note = (f"online keeps {share:.0f}%\nof the offline gain" if share >= 0 else
                "online is slower\nthan SJF-Oracle")
        ax.text(hi.max() + 6, yi, note, va='center', fontsize=7.5, color=MUTED, linespacing=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{TITLES[r.scenario]}, {r.gpus:g} GPUs" for r in d.itertuples()], fontsize=8, color=INK)
    ax.set_ylim(-.6, len(d) - .4)
    ax.set_xlim(lo.min() - 4, hi.max() + 30)
    ax.set_xticks([t for t in range(-40, int(hi.max()) + 1, 10)])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:+.0f}%' if v else '0'))
    ax.set_xlabel('Mean completion time vs SJF-Oracle (left = faster)', fontsize=8, color=MUTED)
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, axis='y')
    ax.tick_params(colors=MUTED, labelsize=8, axis='x')
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(.5, 1.0), handletextpad=.3, columnspacing=1.2)
    fig.text(.5, -.02, 'Congested cases (offline MILP beats SJF-Oracle by >5%). 1-min slots, true durations, '
             'continuous time.\nThe online MILP re-solves at each arrival using only tasks submitted so far; '
             'the offline MILP also knows future arrivals.', ha='center', fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def main():
    runs = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'results' / 'rolling_runs.csv')
    table = summary_table(runs)
    table.round(3).to_csv(ROOT / 'results' / 'rolling_summary.csv', index=False)
    figure(table, ROOT / 'figures' / 'rolling_horizon.png')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(table.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
