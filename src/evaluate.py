"""Continuous-time evaluation of slot schedules produced by the Julia MILP (src/*.jl).

The MILP rounds releases and durations up to a grid of D seconds: r_j = ceil(a_j/D),
q_j = max(1, ceil(p_j/D)). These helpers rebuild that grid on the Python side, run the FIFO/SJF
heuristics on it, and turn an optimized grid schedule back into a continuous-time schedule.
"""
import numpy as np

from src.simulator import POLICY_COLUMNS, simulate, validate_schedule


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
