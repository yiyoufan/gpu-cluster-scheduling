"""Rolling-horizon (online) MILP on the pilot instances, next to the offline MILP and the heuristics.

The online scheduler re-solves the MILP at every arrival with only the tasks submitted so far
(true durations, like SJF-Oracle) and follows the plan until the next arrival; see src/rolling.py.

Usage (repo root, after scripts/run_milp_experiments.py so the offline numbers exist):
    python scripts/run_rolling_horizon.py
    python scripts/run_rolling_horizon.py --machines 1 2 --slots 1
Outputs:
    results/rolling_runs.csv               one row per (scenario, machines, slot)  (committed)
    results/raw/schedules/rh_<key>.csv     online schedules                        (not committed)
    results/raw/rh_epochs/<key>.csv        per-arrival solve statistics            (not committed)
"""
import argparse
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rolling import rolling_horizon  # noqa: E402
from src.simulator import POLICY_COLUMNS, simulate, score, validate_schedule  # noqa: E402

PROCESSED, RESULTS, RAW = ROOT / 'data' / 'processed', ROOT / 'results', ROOT / 'results' / 'raw'
SCENARIOS = ['trace_higher_load', 'trace_lighter', 'stress_compressed_10x']
SHORT = {'FIFO-backfill': 'FIFO', 'SJF-Oracle': 'SJF_oracle', 'SJF-predicted': 'SJF_pred'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenarios', nargs='+', default=SCENARIOS)
    parser.add_argument('--machines', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--slots', nargs='+', type=float, default=[2, 1], help='minutes')
    parser.add_argument('--time-limit', type=float, default=60, help='seconds per re-solve')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out', type=Path, default=RESULTS / 'rolling_runs.csv')
    args = parser.parse_args()
    for sub in ['schedules', 'rh_epochs']:
        (RAW / sub).mkdir(parents=True, exist_ok=True)

    offline = pd.read_csv(RESULTS / 'milp_runs.csv').set_index('key')
    rows = pd.read_csv(args.out).to_dict('records') if args.out.exists() else []
    done = {r['key'] for r in rows}
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    env = gp.Env(empty=True)
    env.setParam('LogToConsole', 0)
    env.start()

    for slot_min in sorted(args.slots, reverse=True):
        for machines in args.machines:
            for scenario in args.scenarios:
                key = f'{scenario}_m{machines}_s{slot_min:g}'
                if key in done:
                    continue
                frame = pd.read_csv(PROCESSED / f'pilot_{scenario}.csv', keep_default_na=False)
                fleet = pool.head(machines)
                row = {'key': key, 'scenario': scenario, 'tasks': len(frame), 'machines': machines,
                       'gpus': float(fleet.cap_gpu.sum()), 'slot_min': slot_min}
                for policy in POLICY_COLUMNS:
                    sched = simulate(frame, fleet, policy)
                    validate_schedule(sched, frame, fleet)
                    row[f'cont_{SHORT[policy]}_s'] = score(sched, frame)['mean_flow_s']
                started = time.perf_counter()
                sched, epochs = rolling_horizon(frame, fleet, int(round(slot_min * 60)), env,
                                                time_limit=args.time_limit, threads=args.threads)
                row['cont_RH_s'] = score(sched, frame)['mean_flow_s']
                row['wall_s'] = time.perf_counter() - started
                if key in offline.index:
                    row['cont_MILP_offline_s'] = offline.at[key, 'cont_MILP_timetable_s']
                    row['offline_status'] = offline.at[key, 'milp_status']
                row.update({'epochs': len(epochs), 'rh_solve_total_s': epochs.runtime_s.sum(),
                            'rh_solve_max_s': epochs.runtime_s.max(),
                            'rh_epochs_time_limited': int(epochs.status.ne('optimal').sum()),
                            'rh_max_queue': int(epochs.free.max()), 'rh_max_vars': int(epochs.vars.max())})
                sched.to_csv(RAW / 'schedules' / f'rh_{key}.csv', index=False)
                epochs.to_csv(RAW / 'rh_epochs' / f'{key}.csv', index=False)
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.out, index=False)
                fmt = lambda k: f'{row[k] / 60:.1f}' if np.isfinite(row.get(k, np.nan)) else '-'
                print(f"{key}: RH {fmt('cont_RH_s')} | offline {fmt('cont_MILP_offline_s')} | "
                      f"SJF-O {fmt('cont_SJF_oracle_s')} | FIFO {fmt('cont_FIFO_s')} min | "
                      f"{row['wall_s']:.0f}s, max re-solve {row['rh_solve_max_s']:.1f}s", flush=True)
    env.dispose()


if __name__ == '__main__':
    main()
