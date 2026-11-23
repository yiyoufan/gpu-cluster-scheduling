"""Correctness checks for src/rolling.py (rolling-horizon MILP).  python -m pytest tests -q"""
import sys
from pathlib import Path

import gurobipy as gp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.milp import execute_timetable, slot_instance, solve_milp  # noqa: E402
from src.rolling import rolling_horizon  # noqa: E402
from src.simulator import score  # noqa: E402
from test_milp import random_instance  # noqa: E402


@pytest.fixture(scope='module')
def env():
    e = gp.Env(empty=True)
    e.setParam('OutputFlag', 0)
    e.start()
    yield e
    e.dispose()


def offline(frame, fleet, env):
    inst = slot_instance(frame, fleet, 300)
    summary, sched, _ = solve_milp(inst, env, time_limit=60, mip_gap=0, threads=1)
    assert summary['milp_status'] == 'optimal'
    return score(execute_timetable(inst, sched), frame)['mean_flow_s']


def online(frame, fleet, env):
    sched, _ = rolling_horizon(frame, fleet, 300, env, mip_gap=0, threads=1)   # validated inside
    return sched


def test_rolling_is_feasible_and_never_beats_offline(env):
    rng = np.random.default_rng(11)
    worse = 0
    for trial in range(30):
        frame, fleet = random_instance(rng, trial)
        rh = score(online(frame, fleet, env), frame)['mean_flow_s']
        off = offline(frame, fleet, env)
        assert rh >= off - 1e-6
        worse += rh > off + 1e-6
    assert worse > 0        # foresight helps on some instances, so the test is not vacuous


def test_rolling_equals_offline_when_everything_arrives_at_once(env):
    rng = np.random.default_rng(12)
    for trial in range(15):
        frame, fleet = random_instance(rng, trial)
        frame['arrival'] = 0.0
        rh = score(online(frame, fleet, env), frame)['mean_flow_s']
        assert abs(rh - offline(frame, fleet, env)) < 1e-6


def test_rolling_never_uses_future_arrivals(env):
    rng = np.random.default_rng(13)
    for trial in range(15):
        frame, fleet = random_instance(rng, trial)
        frame['arrival'] = np.sort(rng.choice(np.arange(0, 1800, 60), len(frame), replace=False)).astype(float)
        cutoff = frame.arrival.iloc[len(frame) // 2]          # first arrival we hide
        seen = frame.loc[frame.arrival < cutoff]
        a, b = online(frame, fleet, env), online(seen, fleet, env)
        before = b.loc[b.start < cutoff].set_index('task_id')
        assert before[['machine', 'start']].equals(a.set_index('task_id').loc[before.index, ['machine', 'start']])
