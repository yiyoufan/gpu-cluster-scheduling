# Online MILP with PREDICTED durations (robustness to prediction error).
#
# `rolling_horizon` (rolling.jl) re-plans at every arrival but plans with the true durations.
# Here the scheduler only sees an estimate est_j of each duration. True durations are revealed
# only when tasks finish, and the plan is repaired on three kinds of events:
#
#   arrival     a new task is submitted;
#   completion  a task finishes (possibly earlier than believed, freeing capacity);
#   overrun     a running task reaches its believed end and is still running. Its remaining time
#               is then re-estimated as max(D, overrun_factor * elapsed), i.e. it is believed to
#               need a fraction of the time it has already used ("the longer it has run, the
#               longer it will still run").
#
# At each event the time-indexed MILP of milp.jl is solved on a grid whose slot 0 starts *now*:
# running tasks are fixed on their machine for ceil(believed remaining / D) slots, waiting tasks
# last ceil(est_j / D) slots. The plan is then executed in continuous time: a waiting task starts
# at now + D * (planned slot) on its planned machine, and runs for its TRUE duration.
#
# Because every belief is consistent at re-plan time (believed running tasks == true running
# tasks) and an overrun triggers a re-plan before any later planned start, a planned start never
# finds its machine busy; the dispatcher still checks real capacity and waits if it would not fit.
#
# `shrink` in [0, 1] is an optional robustness knob: estimates are pulled toward their geometric
# mean, est_j^(1-shrink) * gm^shrink. With noisy predictions it trades sharper job ordering
# (shrink = 0, trust predictions) for less damage from wrong ones (shrink = 1, all tasks look
# alike and the MILP falls back to first-come-first-served packing).

"""Estimates shrunk toward their geometric mean (shrink = 0 leaves them unchanged)."""
shrink_estimates(est, shrink) =
    shrink == 0 ? float.(est) : exp.((1 - shrink) .* log.(est) .+ shrink * sum(log.(est)) / length(est))

"""
    online_predicted(tasks, fleet, slot_seconds, est, env; ...) -> (schedule, epochs)

Event-driven online MILP that plans with estimates `est` (seconds, one per row of `tasks`) and
executes with the true `tasks.duration`. Returns the continuous-time schedule (task_id, machine,
start, finish) and per-re-plan statistics.
"""
function online_predicted(tasks, fleet, slot_seconds, est, env; time_limit = 10.0, threads = 0,
                          mip_gap = 1e-4, overrun_factor = 0.5, shrink = 0.0)
    order = sortperm(collect(zip(tasks.arrival, tasks.task_id)))
    tasks, est = tasks[order, :], shrink_estimates(est[order], shrink)
    @assert all(est .> 0) && all(isfinite, est)
    D = float(slot_seconds)
    n = nrow(tasks)
    a, p = Float64.(tasks.arrival), Float64.(tasks.duration)
    elig = eligibility(tasks, fleet)
    req = Matrix{Float64}(tasks[:, RESOURCES])
    cap = Matrix{Float64}(fleet[:, CAPACITIES])
    @assert all(any(elig; dims = 2)) "A task fits no machine."

    WAIT, RUN, DONE = 1, 2, 3
    state = zeros(Int, n)                       # 0 = not submitted yet
    start, machine = fill(NaN, n), zeros(Int, n)
    believed_end = fill(Inf, n)                 # running tasks only
    plan_time, plan_machine = fill(Inf, n), zeros(Int, n)
    used = zeros(size(cap))
    epochs = DataFrame()
    now, next_arrival = 0.0, 1

    while any(state .!= DONE)
        # 1. Next event time: arrival, true completion, overrun of a belief, or a planned start.
        running = findall(state .== RUN)
        waiting = findall(state .== WAIT)
        candidates = Float64[]
        next_arrival <= n && push!(candidates, a[next_arrival])
        isempty(running) || push!(candidates, minimum(start[running] .+ p[running]))
        isempty(running) || push!(candidates, minimum(believed_end[running]))
        isempty(waiting) || push!(candidates, minimum(plan_time[waiting]))
        now = max(now, minimum(candidates))
        tol = 1e-6

        # 2. Process events at `now`. Completions first, so freed capacity is visible.
        replan = false
        for j in running
            if start[j] + p[j] <= now + tol
                state[j] = DONE
                used[machine[j], :] .-= req[j, :]
                replan = true
            end
        end
        while next_arrival <= n && a[next_arrival] <= now + tol
            state[next_arrival] = WAIT
            next_arrival += 1
            replan = true
        end
        for j in findall(state .== RUN)
            if believed_end[j] <= now + tol           # still running past its believed end
                believed_end[j] = now + max(D, overrun_factor * (now - start[j]))
                replan = true
            end
        end

        # 3. Re-plan with the MILP if anything changed and some task is waiting.
        waiting = findall(state .== WAIT)
        if replan && !isempty(waiting)
            running = findall(state .== RUN)
            idx = [running; waiting]
            nr = length(running)
            q = [max.(1, ceil.(Int, (believed_end[running] .- now) ./ D .- 1e-9));
                 max.(1, ceil.(Int, est[waiting] ./ D .- 1e-9))]
            el = elig[idx, :]
            for (i, j) in enumerate(running)
                el[i, :] .= (1:nrow(fleet)) .== machine[j]
            end
            sub = Instance(tasks[idx, :], fleet, round(Int, D), a[idx] .- now, zeros(Int, length(idx)),
                           q, el, req[idx, :], cap)
            fixed = [trues(nr); falses(length(waiting))]
            s, m, stats = solve_epoch(sub, fixed, a[idx], env; time_limit, threads, mip_gap)
            @assert all(s[fixed] .== 0) "A running task was moved."
            plan_time[waiting] .= now .+ D .* s[nr+1:end]
            plan_machine[waiting] .= m[nr+1:end]
            push!(epochs, (now_s = now, waiting = length(waiting), running = nr, stats...))
        end

        # 4. Dispatch every waiting task whose planned start has come, if it really fits.
        for j in sort(findall((state .== WAIT) .& (plan_time .<= now + tol)); by = j -> (plan_time[j], a[j]))
            mm = plan_machine[j]
            if all(used[mm, :] .+ req[j, :] .<= cap[mm, :] .+ EPS)
                state[j], start[j], machine[j] = RUN, now, mm
                used[mm, :] .+= req[j, :]
                believed_end[j] = now + est[j]
            else
                plan_time[j] = Inf                    # wait for the next re-plan
                @warn "Planned start did not fit; waiting for the next event" task = tasks.task_id[j] now
            end
        end
    end
    schedule = DataFrame(task_id = tasks.task_id, machine = fleet.machine[machine],
                         start = start, finish = start .+ p)
    return schedule, epochs
end

