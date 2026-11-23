# GPU Cluster Scheduling (15.C57 Term Project, Fall 2026)

Which machine should each ML job run on, and when should it start, to minimize average job completion time in a shared GPU cluster? We compare simple rules (FIFO, first-fit, shortest-job-first) against LP and time-indexed MILP models on the Alibaba PAI GPU trace, with the Helios trace as a robustness check.

**Team:** _add names_ · **Due:** Dec 7, 2026 (report, slides, video) · **Talks:** Dec 9–10

## Setup (each teammate, once)

```bash
git clone <repo-url>
cd gpu-cluster-scheduling
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install               # strips notebook outputs before commits
python scripts/download_data.py    # ~850 MB download into data/raw/
```

In VS Code: open the folder, then **Python: Select Interpreter** → `.venv`.

**Gurobi:** `pip install gurobipy` only allows models up to 2,000 variables and 2,000 constraints. Get a free academic license from gurobi.com, run `grbgetkey` on the MIT network or VPN, and keep `gurobi.lic` out of the repo. The gurobipy major version must match the license (error "license is for version 13" → `pip install "gurobipy>=13,<14"`).

**macOS + python.org Python:** if downloads fail with `CERTIFICATE_VERIFY_FAILED`, run
`export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"` first.

## MILP experiments

```bash
python scripts/export_pilot_instances.py   # notebook pipeline -> data/processed/pilot_*.csv
python -m pytest tests -q                  # simulator/LP match the notebook; MILP = brute force on tiny cases
python scripts/run_milp_experiments.py     # resumable grid -> results/milp_runs.csv
```

`src/simulator.py` is the notebook's event simulator; `src/milp.py` is the time-indexed MILP/LP in gurobipy.
An optimized slot schedule is evaluated in continuous time as a timetable (planned start, true duration).

The offline MILP knows every future arrival, so it bounds what any scheduler could achieve. The online
version, `src/rolling.py`, re-solves the MILP at each arrival using only tasks submitted so far:

```bash
python scripts/run_rolling_horizon.py      # -> results/rolling_runs.csv (needs milp_runs.csv first)
python scripts/summarize_rolling.py        # -> results/rolling_summary.csv, figures/rolling_horizon.png
```

## Folder layout

| Folder | What goes there | In git? |
| --- | --- | --- |
| `data/raw/` | Downloaded traces (`alibaba/`, `helios/`) | No |
| `data/processed/` | Cleaned windows, e.g. `window_heavy_day1.parquet` | No |
| `scripts/` | One-off scripts (download, build windows) | Yes |
| `src/` | Shared code: loaders, simulator, baselines, models | Yes |
| `notebooks/` | Exploration, numbered with owner: `01_explore_jobs_FY.ipynb` | Yes (outputs stripped) |
| `results/` | Small CSV tables of metrics | Yes |
| `figures/` | PNGs used in the report and slides | Yes |
| `report/` | Report and slides sources, or a link to Overleaf | Yes |

## Team workflow

1. `git pull` before you start.
2. Work on a branch: `git checkout -b feature/sjf-baseline`.
3. Commit small, clear changes; push the branch; open a pull request; a teammate reviews and merges.
4. Each notebook has one owner. Move code you want to share into `src/`.
5. Never commit data, `.venv/`, or license files (`.gitignore` already blocks them).

## AI use

Per the course GenAI policy, note here and in the report appendix how AI tools were used (e.g., brainstorming, repo setup).
