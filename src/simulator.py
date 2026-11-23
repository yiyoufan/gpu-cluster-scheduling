"""Continuous-time, nonpreemptive list-scheduling simulator.

Ported from notebooks/starting_v1.ipynb (cells 21-25) so scripts and the MILP code share one
implementation. Semantics are unchanged: dispatch on every arrival and completion, release
resources before redispatch, scan past tasks that do not currently fit (greedy backfilling,
no reservations), first-fit placement in fleet row order.

Added: `priority` may be any column of the task frame, and `pinned` optionally restricts each
task to one machine. Together they replay an optimization schedule (its start order and machine
assignment) with true continuous durations.
"""
import heapq

import numpy as np
import pandas as pd

RESOURCES = ['gpu', 'cpu', 'mem']
CAPACITIES = ['cap_gpu', 'cap_cpu', 'cap_mem']
EPS = 1e-8
POLICY_COLUMNS = {'FIFO-backfill': 'arrival', 'SJF-Oracle': 'duration',
                  'SJF-predicted': 'predicted_duration'}
TASK_COLUMNS = ['task_id', 'arrival', 'duration', 'predicted_duration', 'gpu', 'cpu', 'mem',
                'gpu_type_spec']
FLEET_COLUMNS = ['machine', 'gpu_type', 'cap_gpu', 'cap_cpu', 'cap_mem']


def eligibility(frame, fleet):
    """Boolean [task, machine] matrix: GPU type allowed and the whole request fits."""
    request = frame[RESOURCES].to_numpy(float)
    capacity = fleet[CAPACITIES].to_numpy(float)
    spec = frame.gpu_type_spec.fillna('').to_numpy()
    allowed = (spec[:, None] == '') | (spec[:, None] == fleet.gpu_type.to_numpy()[None, :])
    return allowed & (request[:, None, :] <= capacity[None, :, :] + EPS).all(axis=2)


def simulate(frame, fleet, priority='FIFO-backfill', pinned=None):
    """Return a schedule DataFrame (task_id, machine, start, finish).

    priority: a policy name in POLICY_COLUMNS or a column of `frame` (lower runs first;
              ties broken by arrival, then task_id).
    pinned:   optional column of `frame` holding the only machine id each task may use.
    """
    frame = frame.sort_values(['arrival', 'task_id']).reset_index(drop=True)
    fleet = fleet.reset_index(drop=True)
    assert len(frame) and frame.task_id.is_unique
    assert np.isfinite(frame[['arrival', 'duration', *RESOURCES]]).all().all()
    assert frame.arrival.ge(0).all() and frame.duration.gt(0).all()
    column = POLICY_COLUMNS.get(priority, priority)
    prio = frame[column].to_numpy(float)
    assert np.isfinite(prio).all()
    arrival, duration = frame.arrival.to_numpy(float), frame.duration.to_numpy(float)
    request, capacity = frame[RESOURCES].to_numpy(float), fleet[CAPACITIES].to_numpy(float)
    allowed = eligibility(frame, fleet)
    if pinned is not None:
        allowed &= frame[pinned].to_numpy()[:, None] == fleet.machine.to_numpy()[None, :]
    assert allowed.any(axis=1).all(), 'A task cannot fit any eligible machine.'
    task_ids, machines = frame.task_id.to_numpy(), fleet.machine.to_numpy()

    remaining, running, rows = capacity.copy(), [], []
    waiting, pointer, now, n = set(), 0, 0.0, len(frame)
    while pointer < n or waiting or running:
        while running and running[0][0] <= now:
            _, i, m = heapq.heappop(running)
            remaining[m] += request[i]
        while pointer < n and arrival[pointer] <= now:
            waiting.add(pointer)
            pointer += 1
        for i in sorted(waiting, key=lambda i: (prio[i], arrival[i], task_ids[i])):
            choices = np.flatnonzero(allowed[i] & (request[i] <= remaining + EPS).all(axis=1))
            if not len(choices):
                continue
            m = int(choices[0])
            remaining[m] -= request[i]
            heapq.heappush(running, (now + duration[i], i, m))
            rows.append({'task_id': task_ids[i], 'machine': machines[m],
                         'start': now, 'finish': now + duration[i]})
            waiting.remove(i)
        events = ([arrival[pointer]] if pointer < n else []) + ([running[0][0]] if running else [])
        if not events:
            assert not waiting, 'Deadlock: queued tasks cannot be dispatched.'
            break
        assert min(events) > now, 'The event clock must move forward.'
        now = min(events)
    assert len(rows) == n and np.allclose(remaining, capacity, atol=EPS)
    return pd.DataFrame(rows)


def validate_schedule(schedule, frame, fleet):
    """Independent feasibility check; returns the schedule joined with task and machine data."""
    assert len(schedule) == len(frame) and schedule.task_id.is_unique
    assert set(schedule.task_id) == set(frame.task_id)
    assert schedule.machine.isin(fleet.machine).all()
    detail = schedule.merge(frame[['task_id', 'arrival', 'duration', 'gpu_type_spec', *RESOURCES]],
                            on='task_id', validate='one_to_one')
    detail = detail.merge(fleet, on='machine', validate='many_to_one')
    assert (detail.start + EPS >= detail.arrival).all(), 'Task starts before arrival.'
    assert np.allclose(detail.finish - detail.start, detail.duration, rtol=0, atol=1e-6)
    assert (detail.gpu_type_spec.eq('') | detail.gpu_type_spec.eq(detail.gpu_type)).all()
    for _, rows in detail.groupby('machine'):
        req = rows[RESOURCES].to_numpy(float)
        times = np.concatenate([rows.start.to_numpy(), rows.finish.to_numpy()])
        usage = (pd.DataFrame(np.concatenate([req, -req]), index=times, columns=RESOURCES)
                 .groupby(level=0).sum().sort_index().cumsum().to_numpy())
        cap = rows[CAPACITIES].iloc[0].to_numpy(float)
        assert (usage >= -1e-6).all() and (usage <= cap + 1e-6).all(), 'Capacity exceeded.'
    return detail


def score(schedule, frame):
    """Mean flow (completion - original arrival) and wait, in seconds."""
    a = frame.set_index('task_id').arrival.reindex(schedule.task_id).to_numpy(float)
    return {'mean_flow_s': float((schedule.finish.to_numpy() - a).mean()),
            'mean_wait_s': float((schedule.start.to_numpy() - a).mean())}
