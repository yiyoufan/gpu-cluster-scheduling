"""Duration estimates for the robustness study (what the online scheduler is allowed to see).

Usage (repo root, after export_pilot_instances.py):
    python scripts/make_estimates.py

Writes data/processed/estimates_<scenario>.csv: one row per task, one column per estimate source:
    true            exact durations (the information SJF-Oracle and the rolling horizon use)
    predictor       the notebook's leakage-free median predictor (column predicted_duration)
    ln<s>_r<k>      true duration x exp(s * Z), Z ~ N(0, 1) i.i.d. per task, replicate k.
                    s is the standard deviation of the log error; s = 0.5 means a typical
                    estimate is off by a factor of about 1.4 (median |error factor| = e^(0.67 s)).
                    The same draws are used for every policy (common random numbers).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
SCENARIOS = ['trace_lighter', 'trace_higher_load', 'stress_compressed_10x']
SIGMAS = [0.25, 0.5, 1.0]
REPLICATES = 5
SEED = 2026


def main():
    for scenario in SCENARIOS:
        frame = pd.read_csv(PROCESSED / f'pilot_{scenario}.csv', keep_default_na=False)
        frame = frame.sort_values(['arrival', 'task_id']).reset_index(drop=True)
        out = pd.DataFrame({'task_id': frame.task_id, 'true': frame.duration.astype(float),
                            'predictor': frame.predicted_duration.astype(float)})
        # The higher-load and stress scenarios share tasks; seeding by task_id keeps their noise
        # identical, so the two scenarios differ only in arrival times.
        for s in SIGMAS:
            for k in range(REPLICATES):
                z = np.array([np.random.default_rng([SEED, k, int(s * 100), hash_id(t)]).standard_normal()
                              for t in frame.task_id])
                out[f'ln{s:g}_r{k}'] = frame.duration.to_numpy(float) * np.exp(s * z)
        assert (out.drop(columns='task_id') > 0).all().all()
        path = PROCESSED / f'estimates_{scenario}.csv'
        out.to_csv(path, index=False)
        log_err = np.log(out.predictor / out['true'])
        print(f'{scenario}: {len(out)} tasks, {out.shape[1] - 1} estimate columns -> {path.name}; '
              f'predictor log-error sd {log_err.std():.2f}')


def hash_id(task_id):
    """Stable non-negative integer from a task id (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(task_id.encode('utf-8')).digest()[:8], 'little')


if __name__ == '__main__':
    sys.exit(main())
