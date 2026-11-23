"""Checks for the Python side: the event simulator and the slotted heuristics match the notebook.

Run from the repo root:  python -m pytest tests -q
(The MILP/LP models are in Julia; their tests are in test/runtests.jl.)
These need data/processed/ from scripts/export_pilot_instances.py and are skipped otherwise.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import slotted_heuristics  # noqa: E402
from src.simulator import simulate, score, validate_schedule  # noqa: E402

PROCESSED = ROOT / 'data' / 'processed'
pytestmark = pytest.mark.skipif(not (PROCESSED / 'pilot_pool.csv').exists(),
                                reason='run scripts/export_pilot_instances.py first')


def load(name):
    frame = pd.read_csv(PROCESSED / f'pilot_{name}.csv', keep_default_na=False)
    pool = pd.read_csv(PROCESSED / 'pilot_pool.csv').sort_values('machine').reset_index(drop=True)
    return frame, pool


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


def test_slotted_heuristics_reproduce_notebook():
    frame, pool = load('stress_compressed_10x')
    notebook = {1: (8234.1789, 5542.0737, 6390.7579), 5: (2099.9684, 2040.7579, 2060.4947)}
    for machines, values in notebook.items():
        heur = slotted_heuristics(frame, pool.head(machines), 300)
        got = tuple(round(score(heur[p], frame)['mean_flow_s'], 4)
                    for p in ['FIFO-backfill', 'SJF-Oracle', 'SJF-predicted'])
        assert got == values
