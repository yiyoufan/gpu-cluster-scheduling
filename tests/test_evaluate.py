"""Left-shift execution of slot schedules (src/evaluate.py) on random instances.

Self-contained (no data files needed):  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import execute_left_shift, execute_timetable, grid_frame, slotted_heuristics  # noqa: E402
from src.simulator import score  # noqa: E402

D = 300


def random_instance(rng, machines):
    n = int(rng.integers(4, 13))
    frame = pd.DataFrame({
        'task_id': [f't{i}' for i in range(n)],
        'arrival': np.sort(rng.uniform(0, 3600, n)).round(1),
        'duration': rng.uniform(30, 2400, n).round(1),
        'gpu': rng.choice([0.25, 0.5, 1.0, 2.0], n),
        'cpu': rng.choice([4.0, 8.0, 16.0], n),
        'mem': rng.choice([8.0, 32.0], n),
        'gpu_type_spec': '',
    })
    frame['predicted_duration'] = frame.duration * rng.lognormal(0, 1, n)
    fleet = pd.DataFrame({'machine': [f'm{k}' for k in range(machines)], 'gpu_type': 'T4',
                          'cap_gpu': 2.0, 'cap_cpu': 24.0, 'cap_mem': 64.0})
    return frame, fleet


@pytest.mark.parametrize('seed', range(40))
def test_left_shift_is_feasible_and_never_later(seed):
    rng = np.random.default_rng(seed)
    frame, fleet = random_instance(rng, machines=1 + seed % 2)
    plans = []
    for plan in slotted_heuristics(frame, fleet, D).values():    # feasible grid schedules
        delayed = plan.assign(start=plan.start + D * rng.integers(0, 3, len(plan)))  # idle gaps
        plans += [plan] + ([delayed] if _grid_feasible(delayed, frame, fleet) else [])
    for plan in plans:
        assert _grid_feasible(plan, frame, fleet)
        shifted = execute_left_shift(frame, fleet, plan)             # validates capacity itself
        timed = execute_timetable(frame, fleet, plan)
        both = shifted.merge(timed, on='task_id', suffixes=('', '_tt'))
        assert (both.machine == both.machine_tt).all()
        assert (both.start <= both.start_tt + 1e-6).all()
        assert score(shifted, frame)['mean_flow_s'] <= score(timed, frame)['mean_flow_s'] + 1e-6
        for machine, rows in both.groupby('machine'):               # planned order is kept
            planned, actual = rows.start_tt.to_numpy(), rows.start.to_numpy()
            before = planned[:, None] < planned[None, :]              # i planned strictly before j
            assert (actual[:, None] <= actual[None, :] + 1e-9)[before].all()


def _grid_feasible(plan, frame, fleet):
    """Capacity check of a (possibly delayed) grid plan with rounded durations."""
    grid = grid_frame(frame, D).set_index('task_id')
    for machine, rows in plan.groupby('machine'):
        cap = fleet.set_index('machine').loc[machine, ['cap_gpu', 'cap_cpu', 'cap_mem']].to_numpy(float)
        start = rows.start.to_numpy()
        finish = start + grid.duration.reindex(rows.task_id).to_numpy()
        req = grid.loc[rows.task_id, ['gpu', 'cpu', 'mem']].to_numpy(float)
        for t in start:
            if (req[(start <= t) & (t < finish)].sum(axis=0) > cap + 1e-9).any():
                return False
    return True


def test_left_shift_keeps_deliberate_idle_time():
    """A small task planned after a large one must not jump ahead of it on the same machine."""
    frame = pd.DataFrame({'task_id': ['big', 'small'], 'arrival': [300.0, 0.0],
                          'duration': [600.0, 600.0], 'predicted_duration': [600.0, 600.0],
                          'gpu': [2.0, 1.0], 'cpu': [1.0, 1.0], 'mem': [1.0, 1.0], 'gpu_type_spec': ''})
    fleet = pd.DataFrame({'machine': ['m0'], 'gpu_type': 'T4', 'cap_gpu': 2.0, 'cap_cpu': 8.0,
                          'cap_mem': 8.0})
    plan = pd.DataFrame({'task_id': ['big', 'small'], 'machine': 'm0', 'start': [300.0, 900.0]})
    shifted = execute_left_shift(frame, fleet, plan).set_index('task_id')
    assert shifted.loc['big', 'start'] == 300.0      # idle 0..300 kept for the big task
    assert shifted.loc['small', 'start'] == 900.0
