"""Evaluate and summarize the robustness study (online MILP with predicted durations).

Usage (repo root, after scripts/solve_robust.jl):
    python scripts/summarize_robust.py
Writes:
    results/robust_runs.csv       one row per run: online MILP and SJF with the SAME estimates,
                                  FIFO, offline MILP and the true-duration rolling horizon
    results/robust_summary.csv    mean (and min/max over replicates) per scenario x machines x noise
    figures/robustness.png        mean completion time vs prediction error, one panel per case

Every online schedule is re-validated with the independent capacity sweep in src/simulator.py.
Noise levels: 'true' is sigma = 0; 'ln<s>_r<k>' is log-normal noise with log-error sd s,
replicate k; 'predictor' is the notebook's real median predictor (its log-error sd is measured
and used as its x position in the figure).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulator import score, simulate, validate_schedule  # noqa: E402

PROCESSED, RESULTS = ROOT / 'data' / 'processed', ROOT / 'results'
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
# Same entity colors as the other project figures (figures/rolling_horizon.png).
FIFO_C, SJF_C, ONLINE_C, OFFLINE_C = '#eda100', '#eb6834', '#104281', '#2a78d6'
TITLES = {'trace_higher_load': 'Higher load', 'trace_lighter': 'Lighter load',
          'stress_compressed_10x': 'Compressed 10x'}


def noise_of(name):
    if name == 'true':
        return 0.0, 0
    if name == 'predictor':
        return np.nan, 0
    m = re.fullmatch(r'ln([\d.]+)_r(\d+)', name)
    return float(m.group(1)), int(m.group(2))


def evaluate(solves):
    offline = pd.read_csv(RESULTS / 'milp_runs.csv')
    offline = offline.loc[offline.slot_min.eq(1.0)].set_index(['scenario', 'machines'])
    rolling = pd.read_csv(RESULTS / 'rolling_runs.csv')
    rolling = rolling.loc[rolling.slot_min.eq(1.0)].set_index(['scenario', 'machines'])
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    rows, cache = [], {}
    for s in solves.to_dict('records'):
        scenario, machines = s['scenario'], int(s['machines'])
        frame = pd.read_csv(PROCESSED / f'pilot_{scenario}.csv', keep_default_na=False)
        est = pd.read_csv(PROCESSED / f'estimates_{scenario}.csv').set_index('task_id')
        fleet = pool.head(machines)
        frame['estimate'] = est[s['estimate']].reindex(frame.task_id).to_numpy()
        log_err = np.log(frame.estimate / frame.duration)          # error of the raw estimate
        pad, target = s.get('pad', 0.0), s.get('pad_target', 'none')
        pad, target = (0.0, 'none') if pd.isna(pad) or pad == 0 else (float(pad), target)
        if pad > 0:                     # SJF sees exactly the padded estimates the MILP planned with
            mask = np.ones(len(frame)) if target == 'all' else \
                frame.prediction_source.ne('group+role+requests').to_numpy(float)
            frame['estimate'] = frame.estimate * (1 + pad * mask)
        sched = pd.read_csv(RESULTS / 'raw' / 'robust' / f"{s['key']}.csv")
        validate_schedule(sched, frame, fleet)
        sjf = simulate(frame, fleet, priority='estimate')
        validate_schedule(sjf, frame, fleet)
        if (scenario, machines) not in cache:
            cache[scenario, machines] = score(simulate(frame, fleet, 'FIFO-backfill'), frame)['mean_flow_s']
        sigma, rep = noise_of(s['estimate'])
        rows.append({**{k: s[k] for k in ['key', 'scenario', 'tasks', 'machines', 'gpus', 'slot_min',
                                          'estimate', 'shrink']},
                     'pad': pad, 'pad_target': target,
                     'sigma': sigma, 'replicate': rep, 'measured_log_err_sd': log_err.std(),
                     'online_MILP_min': score(sched, frame)['mean_flow_s'] / 60,
                     'SJF_same_estimates_min': score(sjf, frame)['mean_flow_s'] / 60,
                     'FIFO_min': cache[scenario, machines] / 60,
                     'offline_MILP_true_min': offline.at[(scenario, machines), 'cont_MILP_timetable_s'] / 60,
                     'rolling_horizon_true_min': rolling.at[(scenario, machines), 'cont_RH_s'] / 60,
                     **{k: s[k] for k in ['replans', 'solve_total_s', 'solve_max_s',
                                          'replans_time_limited', 'max_waiting']}})
    return pd.DataFrame(rows)


def summarize(runs):
    runs = runs.assign(level=np.where(runs.estimate.eq('predictor'), 'predictor', runs.sigma.astype(str)),
                       online_wins=runs.online_MILP_min < runs.SJF_same_estimates_min - 1e-9)
    g = runs.groupby(['scenario', 'machines', 'gpus', 'shrink', 'pad', 'pad_target', 'level'], sort=False)
    t = g.agg(replicates=('online_MILP_min', 'size'), sigma=('sigma', 'first'),
              measured_log_err_sd=('measured_log_err_sd', 'mean'),
              FIFO_min=('FIFO_min', 'first'),
              SJF_min=('SJF_same_estimates_min', 'mean'), SJF_lo=('SJF_same_estimates_min', 'min'),
              SJF_hi=('SJF_same_estimates_min', 'max'),
              online_MILP_min=('online_MILP_min', 'mean'), online_lo=('online_MILP_min', 'min'),
              online_hi=('online_MILP_min', 'max'),
              online_beats_SJF=('online_wins', 'sum'),
              offline_MILP_true_min=('offline_MILP_true_min', 'first'),
              rolling_horizon_true_min=('rolling_horizon_true_min', 'first'),
              solve_max_s=('solve_max_s', 'max')).reset_index()
    t['online_vs_SJF_pct'] = 100 * (t.online_MILP_min / t.SJF_min - 1)
    t['online_vs_FIFO_pct'] = 100 * (t.online_MILP_min / t.FIFO_min - 1)
    return t


def figure(t, path):
    t = t.loc[t.shrink.eq(0) & t.pad.eq(0)]
    # Skip cases with no queueing, where every policy gives the same schedule (nothing to show).
    spread = t.groupby(['scenario', 'machines']).apply(
        lambda d: max(d.FIFO_min.max(), d.online_hi.max(), d.SJF_hi.max())
        - min(d.FIFO_min.min(), d.online_lo.min(), d.SJF_lo.min()), include_groups=False)
    cases = [(s, m) for s in TITLES for m in sorted(t.machines.unique())
             if (s, m) in spread.index and spread[s, m] > 0.05]
    ncol = 3
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.1 * nrow), dpi=200, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    order = list(TITLES)
    cases = sorted(cases, key=lambda c: (c[1], order.index(c[0])))
    for ax, (scenario, machines) in zip(axes.flat, cases):
        d = t.loc[(t.scenario == scenario) & (t.machines == machines)]
        syn = d.loc[d.level.ne('predictor')].sort_values('sigma')
        pred = d.loc[d.level.eq('predictor')]
        ax.set_facecolor(SURFACE)
        ax.axhline(d.FIFO_min.iloc[0], color=FIFO_C, linewidth=1.5, linestyle=(0, (4, 3)), label='FIFO (uses no estimates)')
        ax.axhline(d.offline_MILP_true_min.iloc[0], color=OFFLINE_C, linewidth=1.5, linestyle=(0, (1, 2)),
                   label='Offline MILP (true lengths + future arrivals)')
        for col, lo, hi, color, marker, label in [
                ('SJF_min', 'SJF_lo', 'SJF_hi', SJF_C, 's', 'SJF with the same estimates'),
                ('online_MILP_min', 'online_lo', 'online_hi', ONLINE_C, 'o', 'Online MILP with the same estimates')]:
            ax.fill_between(syn.sigma, syn[lo], syn[hi], color=color, alpha=.13, linewidth=0)
            ax.plot(syn.sigma, syn[col], color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3)
            if len(pred):
                ax.scatter(pred.measured_log_err_sd, pred[col], s=70, marker=marker, facecolor=SURFACE,
                           edgecolor=color, linewidth=2, zorder=4)
        if len(pred):
            x = pred.measured_log_err_sd.iloc[0]
            ax.annotate('real\npredictor', (x, pred[['SJF_min', 'online_MILP_min']].max(axis=1).iloc[0]),
                        xytext=(0, 8), textcoords='offset points', ha='center', fontsize=6.5, color=MUTED)
        ax.set_title(f'{TITLES[scenario]}, {machines} machine{"s" if machines > 1 else ""} '
                     f'({d.gpus.iloc[0]:g} GPUs)', fontsize=8.5, color=INK, loc='left')
        ax.set_xlim(-.05, 1.1)
        ax.set_xticks([0, .25, .5, 1.0])
        lo_y = min(d.offline_MILP_true_min.min(), d.online_lo.min(), d.SJF_lo.min())
        hi_y = max(d.FIFO_min.max(), d.online_hi.max(), d.SJF_hi.max())
        ax.set_ylim(lo_y - .08 * (hi_y - lo_y), hi_y + .2 * (hi_y - lo_y))
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=7.5)
        ax.grid(axis='y', color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(cases):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('Mean completion time (min)', fontsize=7.5, color=MUTED)
    for ax in axes.flat[:len(cases)]:
        ax.set_xlabel('Prediction error (sd of log error)', fontsize=7.5, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(.5, 1.0))
    fig.text(.5, -.015, 'Lines: mean over 5 noise draws; bands: min to max. Hollow markers: the real median '
             'predictor, placed at its measured error.\nLog error sd 0.5 means a typical estimate is off '
             'by a factor of ~1.4; 1.0, by ~2. Lower is better. 1-minute slots, continuous-time execution.\n'
             'Cases with no queueing (all policies identical) are omitted.',
             ha='center', va='top', fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def main():
    runs = evaluate(pd.read_csv(RESULTS / 'robust_solves.csv', dtype={'estimate': str}))
    runs.round(4).to_csv(RESULTS / 'robust_runs.csv', index=False)
    t = summarize(runs)
    t.round(3).to_csv(RESULTS / 'robust_summary.csv', index=False)
    figure(t, ROOT / 'figures' / 'robustness.png')
    cols = ['scenario', 'machines', 'shrink', 'pad', 'pad_target', 'level', 'replicates', 'FIFO_min',
            'SJF_min', 'online_MILP_min', 'online_vs_SJF_pct', 'online_beats_SJF', 'offline_MILP_true_min',
            'rolling_horizon_true_min', 'solve_max_s']
    base = runs.loc[runs.shrink.eq(0) & runs.pad.eq(0)]
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(t[cols].round(1).to_string(index=False))
        for name, variant, label in [
                ('shrink', runs.loc[runs.shrink.gt(0)], 'Shrinkage (estimates pulled toward their geometric mean)'),
                ('pad', runs.loc[runs.pad.gt(0)], 'Safety margin (estimates padded by x (1 + pad))')]:
            if not len(variant):
                continue
            pair = paired(variant, base)
            pair.round(3).to_csv(RESULTS / f'robust_{name}.csv', index=False)
            print(f'\n{label} vs the plain estimates:')
            print(pair[['scenario', 'machines', 'estimate', 'shrink', 'pad', 'pad_target', 'base_online_min',
                        'online_MILP_min', 'change_pct', 'base_SJF_min', 'SJF_same_estimates_min']]
                  .round(1).to_string(index=False))


def paired(variant, base):
    """Each variant run next to the same instance and estimates without shrinkage or padding."""
    keys = ['scenario', 'machines', 'estimate']
    b = base.set_index(keys)
    idx = pd.MultiIndex.from_frame(variant[keys])
    pair = variant.assign(base_online_min=b.online_MILP_min.reindex(idx).to_numpy(),
                          base_SJF_min=b.SJF_same_estimates_min.reindex(idx).to_numpy())
    pair['change_pct'] = 100 * (pair.online_MILP_min / pair.base_online_min - 1)
    return pair

if __name__ == '__main__':
    main()
