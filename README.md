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

## Robustness to prediction error (online MILP with estimated job lengths)

The rolling horizon above still plans with true job lengths. `src/online.jl` plans only with
estimates and repairs the plan when reality differs: it re-solves at every arrival, at every
completion, and whenever a running task outlives its estimate. Tasks always run for their true length.

```bash
python scripts/make_estimates.py             # estimates: true, real predictor, log-normal noise (sd 0.25/0.5/1, 5 draws)
julia --project=. scripts/solve_robust.jl    # -> results/robust_solves.csv (resumable)
julia --project=. scripts/solve_robust.jl --machines 1 --estimates predictor ln1_r0 ln1_r1 ln1_r2 ln1_r3 ln1_r4 --shrink 0.5
julia --project=. scripts/solve_robust.jl --machines 1 --estimates predictor --pad 0.5 1 --pad-target fallback   # safety margin
python scripts/summarize_robust.py           # -> results/robust_runs.csv, robust_summary.csv, robust_shrink.csv, robust_pad.csv, figures/robustness.png
```

| File | What it is |
| --- | --- |
| `src/online.jl` | Event-driven online MILP with predicted durations; optional shrinkage of estimates |
| `scripts/make_estimates.py` | What the scheduler may see: true lengths, the notebook's predictor, or noisy lengths |
| `scripts/summarize_robust.py` | Re-validates every schedule; compares against SJF given the *same* estimates |
| `report/robustness.md` | Results and how to read them |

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

- Robustness study (`src/online.jl`, `scripts/make_estimates.py`, `scripts/solve_robust.jl`,
  `scripts/summarize_robust.py`, `report/robustness.md`): implemented and written up with Claude Code
  (Anthropic), directed and reviewed by Joey Luo.
