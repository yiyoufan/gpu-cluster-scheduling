# Rolling-horizon (online) version of the time-indexed MILP.
#
# The offline MILP sees every task of the window up front, including tasks that have not been
# submitted yet. Here the scheduler re-optimizes at every arrival using only what it knows then:
#
#   free tasks:   submitted but not started, with their true durations (the information
#                 SJF-Oracle has), and
#   fixed tasks:  already running; they keep their machine until they finish.
#
# It follows the new plan as a timetable until the next arrival, when every task that has not
# started is re-planned. No future arrival is ever used, so this is a deployable online policy
# and its gap to the offline MILP is the value of knowing future arrivals.
#
# Starts are slot-aligned and each task blocks ceil(p/D) slots, as in the offline model, so the
# final schedule is feasible for the offline model too: offline MILP <= rolling horizon.

"""Optimize one rolling-horizon subproblem; returns (start, machine, stats)."""
function solve_epoch(inst::Instance, fixed, key, env; time_limit, threads, mip_gap, seed = 0)
    _, inc_start, inc_machine = best_incumbent(inst, fixed; key)
    built = build_model(inst, env; integer = true, horizon = :tight, incumbent_start = inc_start,
                        fixed)
    model = built.model
    set_start_value.(built.x, start_vector(built, inc_start, inc_machine))
    configure!(model; TimeLimit = float(time_limit), MIPGap = float(mip_gap), Threads = threads,
               Seed = seed, LogFile = "")
    optimize!(model)
    @assert result_count(model) > 0
    start, machine = decode(built, inst, value.(built.x))
    stats = (status = termination_status(model) == MOI.OPTIMAL ? "optimal" : "time_limit",
             runtime_s = solve_time(model), vars = built.n_vars, gap = relative_gap(model))
    release_model!(built)
    return start, machine, stats
end

"""
    rolling_horizon(tasks, fleet, slot_seconds, env; ...) -> (inst, start, machine, epochs)

Online schedule: `start` (slot) and `machine` (index) per task of `inst` (the full instance,
tasks sorted by arrival), and per-arrival solve statistics. In continuous time every task
starts at `start * D` and runs for its true duration.
"""
function rolling_horizon(tasks, fleet, slot_seconds, env; time_limit = 60, threads = 0,
                         mip_gap = 1e-4)
    full = slot_instance(tasks, fleet, slot_seconds)
    D, q, a, n = full.D, full.q, full.arrival, length(full.q)
    start, machine = fill(-1, n), fill(-1, n)
    started = falses(n)
    epochs = DataFrame()
    for now in unique(a)                                   # arrivals are sorted
        # Time has advanced to `now`: every planned task whose start is before now has begun.
        started .|= (start .>= 0) .& (start .* D .< now)
        now_slot = ceil(Int, now / D - 1e-9)
        running = findall(started .& (start .+ q .> now_slot))
        free = findall((a .<= now) .& .!started)           # only tasks submitted by now
        idx = [running; free]
        fixed = [trues(length(running)); falses(length(free))]
        sub_q = [start[running] .+ q[running] .- now_slot; q[free]]
        eligible = full.eligible[idx, :]
        for (i, j) in enumerate(running)                   # running tasks stay where they are
            eligible[i, :] .= (1:nrow(fleet)) .== machine[j]
        end
        sub = Instance(full.tasks[idx, :], full.fleet, D, fill(float(now_slot * D), length(idx)),
                       fill(now_slot, length(idx)), sub_q, eligible, full.requests[idx, :],
                       full.capacities)
        s, m, stats = solve_epoch(sub, fixed, a[idx], env; time_limit, threads, mip_gap)
        @assert all(s[fixed] .== now_slot) "A running task was moved."
        start[free], machine[free] = s[.!fixed], m[.!fixed]
        push!(epochs, (now_s = now, free = length(free), running = length(running), stats...))
    end
    validate_grid(full, start, machine)
    return full, start, machine, epochs
end
