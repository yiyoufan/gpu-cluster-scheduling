"""Batch MILP experiments on the pilot instances (resumable; one CSV row per run).

For every (scenario, machines, slot length) it records, in seconds of mean completion time
from submission:
  * slotted model:     LP bound, MILP incumbent and bound, FIFO / SJF-Oracle / SJF-predicted
  * continuous time:   FIFO / SJF-Oracle / SJF-predicted (event simulator, true durations),
                       MILP executed as a timetable (planned start + true duration), and a
                       work-conserving greedy replay of the MILP plan for contrast.

Usage (repo root):
    python scripts/run_milp_experiments.py                      # full grid
    python scripts/run_milp_experiments.py --time-limit 60 --slots 5 15 --machines 1 2
Outputs:
    results/milp_runs.csv                  summary rows (committed)
    results/raw/schedules/<key>.csv        MILP grid schedules (not committed)
    results/raw/logs/<key>.log             Gurobi logs (not committed)
A run that crashed the process (e.g. out of memory) is recorded as 'crashed' on restart.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.milp import (execute_timetable, replay_greedy, slot_instance, slotted_heuristics,  # noqa: E402
                      solve_lp, solve_milp)
from src.simulator import POLICY_COLUMNS, simulate, score, validate_schedule  # noqa: E402

PROCESSED, RESULTS = ROOT / 'data' / 'processed', ROOT / 'results'
OUT_CSV = RESULTS / 'milp_runs.csv'
RAW = RESULTS / 'raw'
SCENARIOS = ['trace_higher_load', 'trace_lighter', 'stress_compressed_10x']
SHORT = {'FIFO-backfill': 'FIFO', 'SJF-Oracle': 'SJF_oracle', 'SJF-predicted': 'SJF_pred'}


def estimate_size(inst, heuristics):
    """Variables and nonzeros of the 'tight' model, without building it."""
    r, q = inst['release'], inst['q']
    ub = min(h.finish.sum() for h in heuristics.values()) / inst['D']
    lower = r + q
    latest = np.minimum(r.max() + q.sum(), np.floor(ub - (lower.sum() - lower) + 1e-9))
    starts = np.maximum(latest - q - r + 1, 0) * inst['eligible'].sum(axis=1)
    nres = (inst['requests'] > 0).sum(axis=1)
    return int(starts.sum()), int((starts * q * nres).sum() + starts.sum())


def run_one(key, scenario, frame, fleet, slot_s, args, env):
    row = {'key': key, 'scenario': scenario, 'tasks': len(frame), 'machines': len(fleet),
           'gpus': float(fleet.cap_gpu.sum()), 'slot_min': slot_s / 60}
    for policy in POLICY_COLUMNS:
        sched = simulate(frame, fleet, policy)
        validate_schedule(sched, frame, fleet)
        row[f'cont_{SHORT[policy]}_s'] = score(sched, frame)['mean_flow_s']
    inst = slot_instance(frame, fleet, slot_s)
    heur = slotted_heuristics(inst)
    for policy, sched in heur.items():
        row[f'grid_{SHORT[policy]}_s'] = score(sched, frame)['mean_flow_s']
    row['est_vars'], row['est_nnz'] = estimate_size(inst, heur)
    if row['est_nnz'] > args.max_nnz:
        row['milp_status'] = 'skipped_size'
        return row
    best = min(heur.values(), key=lambda h: h.finish.sum())
    row.update(solve_lp(inst, env, horizon='tight', incumbent=best))
    summary, sched, _ = solve_milp(inst, env, time_limit=args.time_limit, threads=args.threads,
                                   log_file=str(RAW / 'logs' / f'{key}.log'))
    row.update(summary)
    if sched is not None:
        sched.to_csv(RAW / 'schedules' / f'{key}.csv', index=False)
        row['cont_MILP_timetable_s'] = score(execute_timetable(inst, sched), frame)['mean_flow_s']
        row['cont_MILP_greedy_s'] = score(replay_greedy(inst, sched), frame)['mean_flow_s']
    return row


def append(row, out):
    frame = pd.DataFrame([row])
    if out.exists():
        frame = pd.concat([pd.read_csv(out), frame], ignore_index=True)
    frame.to_csv(out, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenarios', nargs='+', default=SCENARIOS)
    parser.add_argument('--machines', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--slots', nargs='+', type=float, default=[15, 10, 5, 2, 1], help='minutes')
    parser.add_argument('--time-limit', type=float, default=600)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--max-nnz', type=float, default=40e6)
    parser.add_argument('--mem-limit-gb', type=float, default=10)
    parser.add_argument('--out', type=Path, default=OUT_CSV, help='summary CSV path')
    args = parser.parse_args()

    for sub in ['logs', 'schedules', 'progress']:
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(args.out).key) if args.out.exists() else set()
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    env = gp.Env(empty=True)
    env.setParam('LogToConsole', 0)
    env.setParam('MemLimit', args.mem_limit_gb)
    env.start()

    plan = [(sc, m, s) for s in sorted(args.slots, reverse=True) for m in args.machines for sc in args.scenarios]
    for i, (scenario, machines, slot_min) in enumerate(plan, 1):
        key = f'{scenario}_m{machines}_s{slot_min:g}'
        marker = RAW / 'progress' / f'{key}.started'
        if key in done:
            continue
        if marker.exists():
            append({'key': key, 'scenario': scenario, 'machines': machines, 'slot_min': slot_min,
                    'milp_status': 'crashed'}, args.out)
            print(f'[{i}/{len(plan)}] {key}: previous attempt crashed; recorded and skipped', flush=True)
            continue
        marker.touch()
        frame = pd.read_csv(PROCESSED / f'pilot_{scenario}.csv', keep_default_na=False)
        started = time.perf_counter()
        try:
            row = run_one(key, scenario, frame, pool.head(machines), int(round(slot_min * 60)), args, env)
        except Exception as exc:  # keep the batch going; record what failed
            row = {'key': key, 'scenario': scenario, 'machines': machines, 'slot_min': slot_min,
                   'milp_status': f'error: {type(exc).__name__}: {exc}'[:300]}
            traceback.print_exc()
        row['wall_s'] = time.perf_counter() - started
        append(row, args.out)
        marker.unlink()
        fmt = lambda k: f"{row[k] / 60:.1f}" if isinstance(row.get(k), float) and np.isfinite(row[k]) else '-'
        print(f"[{i}/{len(plan)}] {key}: {row.get('milp_status')} in {row['wall_s']:.0f}s | "
              f"MILP-timetable {fmt('cont_MILP_timetable_s')} vs SJF-O {fmt('cont_SJF_oracle_s')} "
              f"FIFO {fmt('cont_FIFO_s')} min", flush=True)
    env.dispose()


if __name__ == '__main__':
    main()
