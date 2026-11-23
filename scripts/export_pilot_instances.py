"""Export the pilot instances built in notebooks/starting_v1.ipynb to data/processed/.

Runs the notebook's own data-pipeline cells (linkage, filtering, day/pool/window selection,
causal duration prediction) verbatim, so the exported instances are exactly the notebook's.
The CPU-unit audit cells (14-15) are skipped; they do not affect the instances.

Usage (repo root):  python scripts/export_pilot_instances.py
Writes:
    data/processed/pilot_<scenario>.csv   one row per task (scenario = trace_lighter,
                                          trace_higher_load, stress_compressed_10x)
    data/processed/pilot_pool.csv         the 5 T4 machines
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulator import FLEET_COLUMNS, TASK_COLUMNS  # noqa: E402

NOTEBOOK = ROOT / 'notebooks' / 'starting_v1.ipynb'
PIPELINE_CELLS = [1, 3, 4, 6, 7, 9, 10, 11, 12, 17, 18, 19]
EXTRA_COLUMNS = ['historical_machine', 'historical_start', 'historical_finish', 'prediction_source']


def main():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    namespace = {}
    for i in PIPELINE_CELLS:
        assert cells[i]['cell_type'] == 'code', i
        print(f'--- running notebook cell {i}', flush=True)
        exec(''.join(cells[i]['source']), namespace)
    out = ROOT / 'data' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in namespace['scenarios'].items():
        frame[TASK_COLUMNS + EXTRA_COLUMNS].to_csv(out / f'pilot_{name}.csv', index=False)
        print(f'{name}: {len(frame)} tasks -> {out / f"pilot_{name}.csv"}')
    namespace['pool'][FLEET_COLUMNS].to_csv(out / 'pilot_pool.csv', index=False)
    print(f'pool: {len(namespace["pool"])} machines -> {out / "pilot_pool.csv"}')


if __name__ == '__main__':
    main()
