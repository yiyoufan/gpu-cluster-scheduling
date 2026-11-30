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

**Gurobi:** get a free academic license from gurobi.com, run `grbgetkey` on the MIT network or VPN, and keep `gurobi.lic` out of the repo. The MILP code is Julia (JuMP + Gurobi.jl); `Project.toml` pins the Gurobi library to version 13 to match a v13 license. (In Python, `pip install gurobipy` alone only allows models up to 2,000 variables and 2,000 constraints, and its major version must also match the license.)

**macOS + python.org Python:** if downloads fail with `CERTIFICATE_VERIFY_FAILED`, run
`export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"` first.

## MILP experiments (Julia + JuMP + Gurobi)

Once: install Julia (e.g. via `juliaup`), then `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
The optimization models are in Julia; data preparation, the FIFO/SJF simulator, continuous-time
evaluation and figures stay in Python. The two sides exchange schedules as CSV files.

```bash
python scripts/export_pilot_instances.py     # notebook pipeline -> data/processed/pilot_*.csv
julia --project=. test/runtests.jl           # LP = notebook bounds; MILP = brute force; rolling-horizon checks
python -m pytest tests -q                    # simulator and slotted heuristics match the notebook
julia --project=. scripts/solve_milp.jl      # offline MILP + LP -> results/milp_solves.csv (resumable)
julia --project=. scripts/solve_rolling.jl   # online MILP -> results/rolling_solves.csv (resumable)
python scripts/evaluate_milp.py              # continuous time -> results/milp_runs.csv, rolling_runs.csv
python scripts/summarize_milp.py             # -> results/milp_summary.csv, figures/milp_*.png
python scripts/summarize_rolling.py          # -> results/rolling_summary.csv, figures/rolling_horizon.png
```

| File | What it is |
| --- | --- |
| `src/milp.jl` | Time-indexed MILP and LP relaxation in JuMP (proposal eqs. 1-4), with a provably safe tightened horizon |
| `src/rolling.jl` | Online version: re-solves the MILP at each arrival using only tasks submitted so far |
| `src/instance.jl` | Slot rounding, feasible list schedules (incumbent and warm start), grid feasibility check |
| `src/simulator.py` | The notebook's event simulator (FIFO / SJF baselines) and independent schedule validator |
| `src/evaluate.py` | Runs an optimized slot schedule in continuous time with true durations: planned machine and order, each task as early as it fits (never later than the planned start) |

The offline MILP knows every future arrival, so it bounds what any scheduler could achieve on the
instance; the rolling-horizon version measures how much of that is achievable without foresight.

## Folder layout

| Folder | What goes there | In git? |
| --- | --- | --- |
| `data/raw/` | Downloaded traces (`alibaba/`, `helios/`) | No |
| `data/processed/` | Cleaned windows, e.g. `window_heavy_day1.parquet` | No |
| `scripts/` | One-off scripts (download, build windows) | Yes |
| `src/` | Shared code: loaders, simulator, baselines, models (Python and Julia) | Yes |
| `test/`, `tests/` | Julia tests (`runtests.jl`) and Python tests (pytest) | Yes |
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
