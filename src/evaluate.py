"""Continuous-time evaluation of slot schedules produced by the Julia MILP (src/*.jl).

The MILP rounds releases and durations up to a grid of D seconds: r_j = ceil(a_j/D),
q_j = max(1, ceil(p_j/D)). These helpers rebuild that grid on the Python side, run the FIFO/SJF
heuristics on it, and turn an optimized grid schedule back into a continuous-time schedule.
"""
import numpy as np
import pandas as pd

from src.simulator import CAPACITIES, EPS, POLICY_COLUMNS, RESOURCES, simulate, validate_schedule


def grid_frame(frame, slot_seconds):
    """Tasks with arrival and duration rounded up to the slot grid (same rounding as the MILP)."""
    D = slot_seconds
    grid = frame.sort_values(['arrival', 'task_id']).reset_index(drop=True).copy()
    grid['arrival'] = np.ceil(grid.arrival.to_numpy(float) / D) * D
    grid['duration'] = np.maximum(1, np.ceil(grid.duration.to_numpy(float) / D)) * D
    return grid


def slotted_heuristics(frame, fleet, slot_seconds):
    """FIFO / SJF schedules on the rounded grid (all event times are multiples of D)."""
    grid, out = grid_frame(frame, slot_seconds), {}
    for policy in POLICY_COLUMNS:
        sched = simulate(grid, fleet, policy)
        validate_schedule(sched, grid, fleet)
        slots = sched.start.to_numpy() / slot_seconds
        assert np.allclose(slots, np.round(slots)), 'Slotted heuristic is off-grid.'
        out[policy] = sched
    return out


def execute_timetable(frame, fleet, grid_schedule):
    """Run an optimized grid schedule as a timetable with TRUE durations.

    Each task starts exactly at its planned slot time on its planned machine. This is always
    feasible (planned start >= rounded release >= arrival; true duration <= rounded duration, so
    each reservation interval shrinks), and every completion is no later than on the grid.
    """
    true = frame.set_index('task_id').duration
    sched = grid_schedule[['task_id', 'machine', 'start']].copy()
    sched['finish'] = sched.start + true.reindex(sched.task_id).to_numpy()
    validate_schedule(sched, frame, fleet)
    return sched


def execute_left_shift(frame, fleet, grid_schedule):
    """Run an optimized grid schedule with TRUE durations, each task as early as it can go.

    Every task keeps its planned machine and the planned start order on that machine (no task
    overtakes one planned before it), but starts as soon as it has arrived, the task planned just
    before it on that machine has started, and its request fits. The timetable's rounding gaps
    disappear while the idle time the MILP keeps free on purpose is kept: a task never jumps
    ahead of a larger one the plan made it wait for.

    No task starts later than in the timetable. By induction over each machine's order: earlier
    tasks start no later and run no longer than planned, so whatever of them is still running at
    a task's planned start is also running there in the plan, where the task fitted. Its
    candidate start times are its release (arrival, or the previous start) and the completions
    after it; since everything before it has started, usage only falls from then on, so fitting
    at the start means fitting throughout.
    """
    plan = grid_schedule[['task_id', 'machine', 'start']].merge(
        frame[['task_id', 'arrival', 'duration', *RESOURCES]], on='task_id', validate='one_to_one')
    capacity = fleet.set_index('machine')[CAPACITIES]
    rows = []
    for machine, tasks in plan.groupby('machine', sort=False):
        cap = capacity.loc[machine].to_numpy(float)
        starts, finishes, requests = [], [], []
        previous = 0.0
        for task in tasks.sort_values(['start', 'arrival', 'task_id']).itertuples():
            request = np.array([getattr(task, r) for r in RESOURCES], float)
            release = max(task.arrival, previous)
            for t in sorted({release, *(f for f in finishes if f > release)}):
                busy = [i for i in range(len(starts)) if starts[i] <= t < finishes[i]]
                if (sum((requests[i] for i in busy), np.zeros(len(RESOURCES))) + request <= cap + EPS).all():
                    break
            else:
                raise AssertionError(f'{task.task_id} never fits on {machine}.')
            assert t <= task.start + 1e-6, f'{task.task_id} would start later than planned.'
            starts.append(t), finishes.append(t + task.duration), requests.append(request)
            previous = t
            rows.append({'task_id': task.task_id, 'machine': machine, 'start': t,
                         'finish': t + task.duration})
    sched = pd.DataFrame(rows)
    validate_schedule(sched, frame, fleet)
    return sched


def replay_greedy(frame, fleet, grid_schedule):
    """Work-conserving replay: planned machine, priority = planned start, greedy backfilling.

    Unlike the timetable, this starts any task as soon as it fits, so it discards idle time the
    optimizer deliberately kept free for short tasks that arrive later. Reported for contrast.
    """
    plan = grid_schedule.set_index('task_id')
    frame = frame.copy()
    frame['plan_start'] = plan.start.reindex(frame.task_id).to_numpy()
    frame['plan_machine'] = plan.machine.reindex(frame.task_id).to_numpy()
    sched = simulate(frame, fleet, priority='plan_start', pinned='plan_machine')
    validate_schedule(sched, frame, fleet)
    return sched
