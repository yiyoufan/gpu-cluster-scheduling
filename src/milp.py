"""Time-indexed MILP (proposal eqs. 1-4, unit weights) and its LP relaxation, solved with Gurobi.

Binary x[j,m,t] = 1 if task j starts on machine m at the start of slot t (slot length D seconds).
Releases and durations are rounded up to the grid: r_j = ceil(a_j/D), q_j = max(1, ceil(p_j/D)).

    min  (1/N) * sum_{j,m,t} (D*(t + q_j) - a_j) * x[j,m,t]          (mean completion from submission)
    s.t. sum_{m,t} x[j,m,t] = 1                                      for every task j
         sum_j d[j,k] * sum_{s=t-q_j+1..t} x[j,m,s] <= C[m,k]        for every machine m, resource k, slot t
         x binary

Variables exist only for eligible machines (GPU type allowed, whole request fits) and starts
r_j <= t <= L_j - q_j, where L_j is the latest completion slot considered for task j:

  * 'full'  : L_j = max_i r_i + sum_i q_i  (as in the notebook). Valid: an optimal schedule never
              leaves the whole cluster idle after the last release, or shifting everything after that
              idle slot one slot earlier would improve it.
  * 'tight' : additionally L_j <= UB - sum_{i != j} (r_i + q_i), where UB = sum_i (t_i + q_i) of a
              feasible incumbent (best slotted heuristic). Any schedule at least as good as the
              incumbent satisfies this because every other task completes no earlier than r_i + q_i,
              so the optimum is never cut off. The LP over the tightened model is still a valid
              lower bound on the MILP optimum.
"""
import time

import gurobipy as gp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from gurobipy import GRB

from src.simulator import (POLICY_COLUMNS, RESOURCES, CAPACITIES, eligibility, simulate,
                           validate_schedule, score)


def slot_instance(frame, fleet, slot_seconds):
    """Round one continuous instance onto a slot grid (same rounding as the notebook)."""
    frame = frame.sort_values(['arrival', 'task_id']).reset_index(drop=True)
    fleet = fleet.reset_index(drop=True)
    D = slot_seconds
    release = np.ceil(frame.arrival.to_numpy(float) / D).astype(int)
    q = np.maximum(1, np.ceil(frame.duration.to_numpy(float) / D).astype(int))
    grid = frame.copy()
    grid['arrival'], grid['duration'] = release * D, q * D
    return {'frame': frame, 'fleet': fleet, 'grid': grid, 'D': D, 'release': release, 'q': q,
            'eligible': eligibility(frame, fleet), 'requests': frame[RESOURCES].to_numpy(float),
            'capacities': fleet[CAPACITIES].to_numpy(float)}


def slotted_heuristics(inst):
    """FIFO / SJF schedules on the rounded grid (all event times are multiples of D)."""
    out = {}
    for policy in POLICY_COLUMNS:
        sched = simulate(inst['grid'], inst['fleet'], policy)
        validate_schedule(sched, inst['grid'], inst['fleet'])
        slots = sched.start.to_numpy() / inst['D']
        assert np.allclose(slots, np.round(slots)), 'Slotted heuristic is off-grid.'
        out[policy] = sched
    return out


def _slot_totals(inst, schedule):
    """sum_j (t_j + q_j) in slots for a grid schedule."""
    return float(schedule.finish.sum() / inst['D'])


def build_model(inst, env, integer=True, horizon='tight', incumbent=None, fixed=None):
    """fixed: optional boolean mask of tasks that must start exactly at their release slot
    (used by the rolling horizon for tasks that are already running)."""
    r, q, D = inst['release'], inst['q'], inst['D']
    n, n_machines = len(r), len(inst['fleet'])
    a = inst['frame'].arrival.to_numpy(float)
    h_full = int(r.max() + q.sum())
    latest_finish = np.full(n, h_full)
    if horizon == 'tight':
        assert incumbent is not None, "'tight' horizon needs an incumbent schedule"
        ub = _slot_totals(inst, incumbent)
        lower = r + q
        latest_finish = np.minimum(latest_finish, np.floor(ub - (lower.sum() - lower) + 1e-9).astype(int))
        assert (latest_finish >= r + q).all()
    if fixed is not None:
        latest_finish = np.where(fixed, r + q, latest_finish)
    H = int(latest_finish.max())

    J, M, T = [], [], []
    for j in range(n):
        starts = np.arange(r[j], latest_finish[j] - q[j] + 1)
        for m in np.flatnonzero(inst['eligible'][j]):
            J.append(np.full(len(starts), j)); M.append(np.full(len(starts), m)); T.append(starts)
    J, M, T = (np.concatenate(v).astype(np.int64) for v in (J, M, T))
    nv = len(J)
    objective = ((T + q[J]) * D - a[J]) / n

    A_assign = sp.csr_matrix((np.ones(nv), (J, np.arange(nv))), shape=(n, nv))
    rows, cols, vals = [], [], []
    for k in range(len(RESOURCES)):
        d = inst['requests'][J, k]
        v = np.flatnonzero(d > 0)
        lens = q[J[v]]
        offsets = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        rows.append(np.repeat((M[v] * len(RESOURCES) + k) * H + T[v], lens) + offsets)
        cols.append(np.repeat(v, lens))
        vals.append(np.repeat(d[v], lens))
    A_cap = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_machines * len(RESOURCES) * H, nv))
    rhs = np.repeat(inst['capacities'].ravel(), H)
    nonempty = np.diff(A_cap.indptr) > 0
    A_cap, rhs = A_cap[nonempty], rhs[nonempty]

    model = gp.Model(env=env)
    x = model.addMVar(nv, lb=0.0, ub=1.0, obj=objective,
                      vtype=GRB.BINARY if integer else GRB.CONTINUOUS, name='x')
    model.addMConstr(A_assign, x, '=', np.ones(n), name='assign')
    model.addMConstr(A_cap, x, '<', rhs, name='cap')
    model.ModelSense = GRB.MINIMIZE
    return {'model': model, 'x': x, 'J': J, 'M': M, 'T': T, 'H': H, 'H_full': h_full,
            'objective': objective, 'n_vars': nv, 'n_rows': n + A_cap.shape[0],
            'nnz': int(A_assign.nnz + A_cap.nnz)}


def start_vector(built, inst, schedule):
    """0/1 vector for a grid schedule, in this model's variable order."""
    lookup = {key: i for i, key in enumerate(zip(built['J'], built['M'], built['T']))}
    tasks = {name: j for j, name in enumerate(inst['frame'].task_id)}
    machines = {name: m for m, name in enumerate(inst['fleet'].machine)}
    vec = np.zeros(built['n_vars'])
    for row in schedule.itertuples():
        vec[lookup[(tasks[row.task_id], machines[row.machine], int(round(row.start / inst['D'])))]] = 1
    assert vec.sum() == len(inst['frame'])
    return vec


def decode(built, inst, vector):
    """Grid schedule from a (near-)integral solution vector; validated independently."""
    vector = np.round(np.asarray(vector))        # solvers return e.g. 1.0000000000000002 / -4e-15
    pick = vector > 0.5
    j, m, t = built['J'][pick], built['M'][pick], built['T'][pick]
    assert len(j) == len(inst['frame']) and len(set(j)) == len(j)
    D = inst['D']
    schedule = pd.DataFrame({'task_id': inst['frame'].task_id.to_numpy()[j],
                             'machine': inst['fleet'].machine.to_numpy()[m],
                             'start': t * D, 'finish': (t + inst['q'][j]) * D})
    validate_schedule(schedule, inst['grid'], inst['fleet'])
    return schedule


def solve_lp(inst, env, horizon='full', incumbent=None, log_file=''):
    started = time.perf_counter()
    built = build_model(inst, env, integer=False, horizon=horizon, incumbent=incumbent)
    build_s = time.perf_counter() - started
    model = built['model']
    model.Params.LogFile = log_file
    model.optimize()
    assert model.Status == GRB.OPTIMAL, f'LP status {model.Status}'
    out = {'lp_bound_s': model.ObjVal, 'lp_build_s': build_s, 'lp_solve_s': model.Runtime,
           'lp_vars': built['n_vars'], 'lp_horizon': built['H']}
    model.dispose()
    return out


def solve_milp(inst, env, time_limit, horizon='tight', warm_start=True, mip_gap=1e-4,
               threads=0, seed=0, log_file=''):
    """Solve the slotted MILP. Returns (summary dict, grid schedule or None, heuristics dict)."""
    heuristics = slotted_heuristics(inst)
    best = min(heuristics, key=lambda p: _slot_totals(inst, heuristics[p]))
    started = time.perf_counter()
    built = build_model(inst, env, integer=True, horizon=horizon, incumbent=heuristics[best])
    build_s = time.perf_counter() - started
    model, x = built['model'], built['x']
    if warm_start:
        x.Start = start_vector(built, inst, heuristics[best])
    p = model.Params
    p.TimeLimit, p.MIPGap, p.Threads, p.Seed, p.LogFile = time_limit, mip_gap, threads, seed, log_file
    model.optimize()
    summary = {'milp_status': {GRB.OPTIMAL: 'optimal', GRB.TIME_LIMIT: 'time_limit'}.get(
                   model.Status, str(model.Status)),
               'milp_obj_s': np.nan, 'milp_bound_s': model.ObjBound, 'milp_gap': np.nan,
               'milp_runtime_s': model.Runtime, 'milp_nodes': model.NodeCount,
               'milp_build_s': build_s, 'milp_vars': built['n_vars'], 'milp_rows': built['n_rows'],
               'milp_nnz': built['nnz'], 'horizon_full': built['H_full'],
               'horizon_used': built['H'], 'warm_start_policy': best}
    schedule = None
    if model.SolCount > 0:
        summary['milp_obj_s'], summary['milp_gap'] = model.ObjVal, model.MIPGap
        schedule = decode(built, inst, x.X)
        assert np.isclose(score(schedule, inst['frame'])['mean_flow_s'], model.ObjVal, atol=1e-4)
    model.dispose()
    return summary, schedule, heuristics


def execute_timetable(inst, grid_schedule):
    """Run the optimized grid schedule as a timetable with TRUE durations.

    Each task starts exactly at its planned slot time on its planned machine. This is always
    feasible (planned start >= rounded release >= arrival; true duration <= rounded duration, so
    each reservation interval shrinks), and every completion is no later than on the grid.
    """
    true = inst['frame'].set_index('task_id').duration
    sched = grid_schedule[['task_id', 'machine', 'start']].copy()
    sched['finish'] = sched.start + true.reindex(sched.task_id).to_numpy()
    validate_schedule(sched, inst['frame'], inst['fleet'])
    return sched


def replay_greedy(inst, grid_schedule):
    """Work-conserving replay: planned machine, priority = planned start, greedy backfilling.

    Unlike the timetable, this starts any task as soon as it fits, so it discards idle time the
    optimizer deliberately kept free for short tasks that arrive later. Reported for contrast.
    """
    plan = grid_schedule.set_index('task_id')
    frame = inst['frame'].copy()
    frame['plan_start'] = plan.start.reindex(frame.task_id).to_numpy()
    frame['plan_machine'] = plan.machine.reindex(frame.task_id).to_numpy()
    sched = simulate(frame, inst['fleet'], priority='plan_start', pinned='plan_machine')
    validate_schedule(sched, frame, inst['fleet'])
    return sched
