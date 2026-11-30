"""Evaluate the Julia MILP and rolling-horizon schedules in continuous time, next to FIFO / SJF.

Run after the Julia solves (repo root):
    julia --project=. scripts/solve_milp.jl        # -> results/milp_solves.csv, raw/schedules/<key>.csv
    julia --project=. scripts/solve_rolling.jl     # -> results/rolling_solves.csv, raw/schedules/rh_<key>.csv
    python scripts/evaluate_milp.py                # -> results/milp_runs.csv, results/rolling_runs.csv

Every schedule is re-validated here with the independent capacity sweep in src/simulator.py, and
its grid objective is checked against the value Gurobi reported. Times are seconds of mean
completion from submission:
    cont_*        continuous time, true durations (event simulator for FIFO / SJF)
    grid_*        FIFO / SJF on the slotted grid
    cont_MILP_leftshift_s   offline MILP schedule, planned machine and order, each task as early as
                            it fits (the headline offline number; never later than the timetable)
    cont_MILP_timetable_s   offline MILP schedule run as a timetable (planned start, true duration)
    cont_MILP_greedy_s      work-conserving greedy replay of the MILP plan, for contrast
    cont_RH_s               rolling-horizon (online) MILP
    cont_MILP_offline_s     (rolling_runs.csv) the offline reference, = cont_MILP_leftshift_s
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import (execute_left_shift, execute_timetable, grid_frame, replay_greedy,  # noqa: E402
                          slotted_heuristics)
from src.simulator import POLICY_COLUMNS, simulate, score, validate_schedule  # noqa: E402

PROCESSED, RESULTS = ROOT / 'data' / 'processed', ROOT / 'results'
SCHEDULES = RESULTS / 'raw' / 'schedules'
SHORT = {'FIFO-backfill': 'FIFO', 'SJF-Oracle': 'SJF_oracle', 'SJF-predicted': 'SJF_pred'}
ID = ['key', 'scenario', 'tasks', 'machines', 'gpus', 'slot_min']


def load(scenario, machines):
    frame = pd.read_csv(PROCESSED / f'pilot_{scenario}.csv', keep_default_na=False)
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    return frame, pool.head(int(machines))


def continuous_baselines(frame, fleet):
    out = {}
    for policy in POLICY_COLUMNS:
        sched = simulate(frame, fleet, policy)
        validate_schedule(sched, frame, fleet)
        out[f'cont_{SHORT[policy]}_s'] = score(sched, frame)['mean_flow_s']
    return out


def evaluate_offline(solves):
    rows = []
    for solve in solves.to_dict('records'):
        frame, fleet = load(solve['scenario'], solve['machines'])
        D = int(round(solve['slot_min'] * 60))
        row = {k: solve.get(k) for k in ID}
        row.update(continuous_baselines(frame, fleet))
        for policy, sched in slotted_heuristics(frame, fleet, D).items():
            row[f'grid_{SHORT[policy]}_s'] = score(sched, frame)['mean_flow_s']
        row.update({k: v for k, v in solve.items() if k not in ID})
        path = SCHEDULES / f"{solve['key']}.csv"
        if np.isfinite(solve.get('milp_obj_s', np.nan)) and path.exists():
            plan = pd.read_csv(path)
            validate_schedule(plan, grid_frame(frame, D), fleet)
            grid_obj = score(plan, frame)['mean_flow_s']
            assert abs(grid_obj - solve['milp_obj_s']) < 1e-3, f"{solve['key']}: schedule != Gurobi objective"
            row['cont_MILP_leftshift_s'] = score(execute_left_shift(frame, fleet, plan), frame)['mean_flow_s']
            row['cont_MILP_timetable_s'] = score(execute_timetable(frame, fleet, plan), frame)['mean_flow_s']
            assert row['cont_MILP_leftshift_s'] <= row['cont_MILP_timetable_s'] + 1e-6
            row['cont_MILP_greedy_s'] = score(replay_greedy(frame, fleet, plan), frame)['mean_flow_s']
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_rolling(solves, offline):
    offline = offline.set_index('key')
    rows = []
    for solve in solves.to_dict('records'):
        frame, fleet = load(solve['scenario'], solve['machines'])
        row = {k: solve.get(k) for k in ID}
        row.update(continuous_baselines(frame, fleet))
        sched = pd.read_csv(SCHEDULES / f"rh_{solve['key']}.csv")
        validate_schedule(sched, frame, fleet)          # also checks start >= submission
        row['cont_RH_s'] = score(sched, frame)['mean_flow_s']
        if solve['key'] in offline.index:
            row['cont_MILP_offline_s'] = offline.at[solve['key'], 'cont_MILP_leftshift_s']
            row['offline_status'] = offline.at[solve['key'], 'milp_status']
        row.update({k: v for k, v in solve.items() if k not in ID})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    offline = evaluate_offline(pd.read_csv(RESULTS / 'milp_solves.csv'))
    offline.to_csv(RESULTS / 'milp_runs.csv', index=False)
    print(f'results/milp_runs.csv: {len(offline)} runs, status {offline.milp_status.value_counts().to_dict()}')
    if (RESULTS / 'rolling_solves.csv').exists():
        rolling = evaluate_rolling(pd.read_csv(RESULTS / 'rolling_solves.csv'), offline)
        rolling.to_csv(RESULTS / 'rolling_runs.csv', index=False)
        print(f'results/rolling_runs.csv: {len(rolling)} runs')


if __name__ == '__main__':
    main()
