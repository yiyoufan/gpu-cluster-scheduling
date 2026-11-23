"""Correctness checks for src/simulator.py and src/milp.py.

Run from the repo root:  python -m pytest tests -q
The regression tests need data/processed/ from scripts/export_pilot_instances.py and are
skipped otherwise; the brute-force tests need only gurobipy.
"""
import math
import sys
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.milp import slot_instance, slotted_heuristics, solve_lp, solve_milp  # noqa: E402
from src.simulator import CAPACITIES, RESOURCES, simulate, score, validate_schedule  # noqa: E402

PROCESSED = ROOT / 'data' / 'processed'
needs_data = pytest.mark.skipif(not (PROCESSED / 'pilot_pool.csv').exists(),
                                reason='run scripts/export_pilot_instances.py first')


@pytest.fixture(scope='module')
def env():
    e = gp.Env(empty=True)
    e.setParam('OutputFlag', 0)
    e.start()
    yield e
    e.dispose()


def load(name):
    frame = pd.read_csv(PROCESSED / f'pilot_{name}.csv', keep_default_na=False)
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    return frame, pool


@needs_data
def test_simulator_reproduces_notebook_metrics():
    expected = {('trace_lighter', 'FIFO-backfill'): 14.9683, ('trace_higher_load', 'FIFO-backfill'): 22.7836,
                ('stress_compressed_10x', 'FIFO-backfill'): 24.9896,
                ('stress_compressed_10x', 'SJF-Oracle'): 23.8465,
                ('stress_compressed_10x', 'SJF-predicted'): 23.9475}
    for (name, policy), minutes in expected.items():
        frame, pool = load(name)
        sched = simulate(frame, pool, policy)
        validate_schedule(sched, frame, pool)
        assert round(score(sched, frame)['mean_flow_s'] / 60, 4) == minutes


@needs_data
def test_gurobi_lp_and_slotted_heuristics_reproduce_notebook(env):
    frame, pool = load('stress_compressed_10x')
    notebook_lp = {1: 5147.731579, 2: 3163.192105, 3: 2517.402632, 4: 2194.507895, 5: 2007.402632}
    notebook_grid = {1: (8234.1789, 5542.0737, 6390.7579), 5: (2099.9684, 2040.7579, 2060.4947)}
    for machines, bound in notebook_lp.items():
        inst = slot_instance(frame, pool.head(machines), 300)
        assert abs(solve_lp(inst, env)['lp_bound_s'] - bound) < 1e-3
        if machines in notebook_grid:
            heur = slotted_heuristics(inst)
            got = tuple(round(score(heur[p], frame)['mean_flow_s'], 4)
                        for p in ['FIFO-backfill', 'SJF-Oracle', 'SJF-predicted'])
            assert got == notebook_grid[machines]


def brute_force(inst, extra_slots=4):
    """Exhaustive search over a horizon deliberately longer than the model's."""
    frame, D, r, q = inst['frame'], inst['D'], inst['release'], inst['q']
    n, a = len(frame), frame.arrival.to_numpy(float)
    H = int(r.max() + q.sum() + extra_slots)
    req, cap = inst['requests'], inst['capacities']
    opts = [sorted(((m, t) for m in np.flatnonzero(inst['eligible'][j])
                    for t in range(r[j], H - q[j] + 1)), key=lambda o: o[1]) for j in range(n)]
    usage, best, order = np.zeros((len(cap), H, len(RESOURCES))), [math.inf], np.argsort(-q)

    def dfs(k, cost):
        if k == n:
            best[0] = min(best[0], cost)
            return
        j = order[k]
        for m, t in opts[j]:
            add = (t + q[j]) * D - a[j]
            if cost + add >= best[0] - 1e-9:
                break
            seg = usage[m, t:t + q[j]]
            if (seg + req[j] <= cap[m] + 1e-9).all():
                seg += req[j]
                dfs(k + 1, cost + add)
                seg -= req[j]
    dfs(0, 0.0)
    return best[0] / n


def random_instance(rng, trial):
    n, two_types = int(rng.integers(3, 6)), trial % 3 == 0
    fleet = pd.DataFrame({'machine': ['A', 'B'], 'gpu_type': ['T4', 'P100' if two_types else 'T4'],
                          'cap_gpu': [2.] * 2, 'cap_cpu': [8.] * 2, 'cap_mem': [32.] * 2})
    frame = pd.DataFrame({'task_id': [f't{j}' for j in range(n)],
                          'arrival': np.sort(rng.integers(0, 900, n)).astype(float),
                          'duration': rng.integers(60, 1300, n).astype(float),
                          'gpu': rng.choice([.25, .5, 1., 1.5, 2.], n),
                          'cpu': rng.integers(1, 9, n).astype(float),
                          'mem': rng.choice([4., 8., 16., 24., 32.], n),
                          'gpu_type_spec': rng.choice(['', '', '', 'T4', 'P100'] if two_types else [''], n)})
    frame['predicted_duration'] = frame.duration * rng.uniform(.5, 1.5, n)
    return frame, fleet


@pytest.mark.parametrize('horizon', ['full', 'tight'])
def test_milp_matches_brute_force(env, horizon):
    rng = np.random.default_rng(7)
    strictly_better_than_heuristics = 0
    for trial in range(40):
        frame, fleet = random_instance(rng, trial)
        inst = slot_instance(frame, fleet, 300)
        summary, sched, heur = solve_milp(inst, env, time_limit=60, horizon=horizon, mip_gap=0)
        assert summary['milp_status'] == 'optimal'
        assert abs(summary['milp_obj_s'] - brute_force(inst)) < 1e-6
        lp = solve_lp(inst, env)['lp_bound_s']
        best_heur = min(score(s, inst['frame'])['mean_flow_s'] for s in heur.values())
        assert lp <= summary['milp_obj_s'] + 1e-6 <= best_heur + 2e-6
        strictly_better_than_heuristics += summary['milp_obj_s'] < best_heur - 1e-6
    assert strictly_better_than_heuristics > 0
