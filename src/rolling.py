"""Rolling-horizon (online) version of the time-indexed MILP.

The offline MILP in src/milp.py sees every task of the window up front, including tasks that
have not been submitted yet. Here the scheduler re-optimizes at every arrival using only what it
knows at that moment:

  * free tasks:  submitted but not started, with their true durations (the same information
                 SJF-Oracle has), and
  * fixed tasks: already running; they keep their machine until they finish.

It then follows the new plan as a timetable until the next arrival, when every task that has
not started yet is re-planned. No future arrival is ever used, so this is a deployable online
policy, and the gap between it and the offline MILP is the value of knowing future arrivals.

Every start is slot-aligned and each task blocks ceil(p/D) slots, exactly as in the offline
slotted model, so the final schedule is feasible there too: offline MILP <= rolling horizon.
"""
import math
import time

import numpy as np
import pandas as pd
from gurobipy import GRB

from src.milp import build_model, decode, slot_instance, start_vector
from src.simulator import EPS, validate_schedule


def serial_schedule(inst, order, fixed):
    """Feasible grid schedule: fixed tasks at their release, then each free task in `order` at the
    earliest slot (first machine on ties) where it fits for q consecutive slots."""
    r, q = inst['release'], inst['q']
    req, cap, elig = inst['requests'], inst['capacities'], inst['eligible']
    t0 = int(r.min())
    H = int(r.max() - t0 + q.sum() + 1)          # serial placement never needs more
    usage = np.zeros((len(cap), H, req.shape[1]))
    start, machine = np.full(len(r), -1), np.full(len(r), -1)
    for j in [*np.flatnonzero(fixed), *[j for j in order if not fixed[j]]]:
        best = None
        for m in np.flatnonzero(elig[j]):
            fits = (usage[m] + req[j] <= cap[m] + EPS).all(axis=1)
            blocked = np.concatenate([[0], np.cumsum(~fits)])
            cand = np.arange(r[j] - t0, H - q[j] + 1)
            if fixed[j]:
                cand = cand[:1]
            ok = blocked[cand + q[j]] == blocked[cand]
            if ok.any() and (best is None or cand[ok.argmax()] < best[0]):
                best = (int(cand[ok.argmax()]), m)
        assert best is not None, 'A task (or a running task) does not fit.'
        s, m = best
        usage[m, s:s + q[j]] += req[j]
        start[j], machine[j] = s + t0, m
    D = inst['D']
    return pd.DataFrame({'task_id': inst['frame'].task_id.to_numpy(),
                         'machine': inst['fleet'].machine.to_numpy()[machine],
                         'start': start * D, 'finish': (start + q) * D})


def solve_epoch(inst, fixed, env, time_limit, threads, mip_gap, seed=0, log_file=''):
    """Optimize one rolling-horizon subproblem; returns (grid schedule, stats)."""
    q, order_key = inst['q'], inst['frame'].orig_arrival.to_numpy()
    orders = [np.lexsort((order_key, q)), np.argsort(order_key, kind='stable')]   # SJF, FIFO
    incumbents = [serial_schedule(inst, o, fixed) for o in orders]
    best = min(incumbents, key=lambda s: s.finish.sum())
    started = time.perf_counter()
    built = build_model(inst, env, integer=True, horizon='tight', incumbent=best, fixed=fixed)
    model, x = built['model'], built['x']
    x.Start = start_vector(built, inst, best)
    p = model.Params
    p.TimeLimit, p.MIPGap, p.Threads, p.Seed, p.LogFile = time_limit, mip_gap, threads, seed, log_file
    model.optimize()
    assert model.SolCount > 0
    schedule = decode(built, inst, x.X)
    stats = {'status': 'optimal' if model.Status == GRB.OPTIMAL else 'time_limit',
             'runtime_s': model.Runtime, 'build_s': time.perf_counter() - started - model.Runtime,
             'vars': built['n_vars'], 'gap': model.MIPGap}
    model.dispose()
    return schedule, stats


def rolling_horizon(frame, fleet, slot_seconds, env, time_limit=60, threads=0, mip_gap=1e-4,
                    log_file=''):
    """Online schedule in continuous time (slot-aligned starts, true durations).

    Returns (schedule with task_id/machine/start/finish, per-epoch stats DataFrame).
    """
    full = slot_instance(frame, fleet, slot_seconds)
    f, D, q = full['frame'], full['D'], full['q']
    fleet = full['fleet']
    arrival = f.arrival.to_numpy(float)
    n = len(f)
    start_slot, machine = np.full(n, -1), np.full(n, -1)
    started = np.zeros(n, bool)
    machine_index = {name: m for m, name in enumerate(fleet.machine)}
    epochs = []
    for now in np.unique(arrival):
        # Time has advanced to `now`: every planned task whose start is before now has begun.
        started |= (start_slot >= 0) & (start_slot * D < now)
        now_slot = math.ceil(now / D - 1e-9)
        running = started & (start_slot + q > now_slot)
        free = (arrival <= now) & ~started            # only tasks submitted by now are visible
        idx = np.concatenate([np.flatnonzero(running), np.flatnonzero(free)])
        fixed = np.arange(len(idx)) < running.sum()
        sub_q = np.where(fixed, start_slot[idx] + q[idx] - now_slot, q[idx])
        eligible = full['eligible'][idx].copy()
        eligible[fixed] = np.arange(len(fleet))[None, :] == machine[idx[fixed]][:, None]
        sub = f.iloc[idx].reset_index(drop=True).assign(orig_arrival=arrival[idx],
                                                        arrival=now_slot * D, duration=sub_q * D)
        inst = {'frame': sub, 'fleet': fleet, 'grid': sub, 'D': D,
                'release': np.full(len(idx), now_slot), 'q': sub_q, 'eligible': eligible,
                'requests': full['requests'][idx], 'capacities': full['capacities']}
        plan, stats = solve_epoch(inst, fixed, env, time_limit, threads, mip_gap, log_file=log_file)
        slots = np.round(plan.start.to_numpy() / D).astype(int)
        assert (slots[fixed] == now_slot).all(), 'A running task was moved.'
        start_slot[idx[~fixed]] = slots[~fixed]
        machine[idx[~fixed]] = plan.machine[~fixed].map(machine_index).to_numpy()
        epochs.append({'now_s': now, 'free': int(free.sum()), 'running': int(running.sum()), **stats})
    assert (start_slot >= 0).all()
    start = start_slot * float(D)
    schedule = pd.DataFrame({'task_id': f.task_id.to_numpy(), 'machine': fleet.machine.to_numpy()[machine],
                             'start': start, 'finish': start + f.duration.to_numpy(float)})
    validate_schedule(schedule, f, fleet)
    return schedule, pd.DataFrame(epochs)
