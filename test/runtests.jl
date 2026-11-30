# Correctness checks for the JuMP models.   Run from the repo root:  julia --project=. test/runtests.jl
#
# The LP regression test needs data/processed/ (python scripts/export_pilot_instances.py) and is
# skipped otherwise; everything else builds tiny random instances and needs only Gurobi.
using DataFrames
using GPUScheduling
using Random
using StableRNGs
using Test

const PROCESSED = joinpath(dirname(@__DIR__), "data", "processed")
const ENV_ = gurobi_env()

function random_instance(rng, trial)
    n, two_types = rand(rng, 3:5), trial % 3 == 0
    fleet = DataFrame(machine = ["A", "B"], gpu_type = ["T4", two_types ? "P100" : "T4"],
                      cap_gpu = [2.0, 2.0], cap_cpu = [8.0, 8.0], cap_mem = [32.0, 32.0])
    tasks = DataFrame(task_id = ["t$j" for j in 1:n], arrival = sort(float.(rand(rng, 0:899, n))),
                      duration = float.(rand(rng, 60:1299, n)),
                      gpu = rand(rng, [0.25, 0.5, 1.0, 1.5, 2.0], n), cpu = float.(rand(rng, 1:8, n)),
                      mem = rand(rng, [4.0, 8.0, 16.0, 24.0, 32.0], n),
                      gpu_type_spec = rand(rng, two_types ? ["", "", "", "T4", "P100"] : [""], n))
    return tasks, fleet
end

"""Exhaustive search over a horizon deliberately longer than the model's."""
function brute_force(inst; extra_slots = 4)
    r, q, D, a, n = inst.release, inst.q, inst.D, inst.arrival, length(inst.q)
    H = maximum(r) + sum(q) + extra_slots
    req, cap = inst.requests, inst.capacities
    opts = [sort([(m, t) for m in findall(inst.eligible[j, :]) for t in r[j]:(H - q[j])]; by = last)
            for j in 1:n]
    usage = zeros(size(cap, 1), H, size(req, 2))
    best, order = Ref(Inf), sortperm(-q)
    function dfs(k, cost)
        if k > n
            best[] = min(best[], cost)
            return
        end
        j = order[k]
        for (m, t) in opts[j]
            add = (t + q[j]) * D - a[j]
            cost + add >= best[] - 1e-9 && break
            seg = view(usage, m, (t + 1):(t + q[j]), :)
            if all(seg .+ req[j:j, :] .<= cap[m:m, :] .+ 1e-9)
                seg .+= req[j:j, :]
                dfs(k + 1, cost + add)
                seg .-= req[j:j, :]
            end
        end
    end
    dfs(1, 0.0)
    return best[] / n
end

continuous_flow(inst, start) =
    sum(start .* inst.D .+ inst.tasks.duration .- inst.arrival) / length(start)

function offline(tasks, fleet)
    inst = slot_instance(tasks, fleet, 300)
    summary, start, _ = solve_milp(inst, ENV_; time_limit = 60, mip_gap = 0, threads = 1)
    @assert summary["milp_status"] == "optimal"
    return continuous_flow(inst, start)
end

online(tasks, fleet) = rolling_horizon(tasks, fleet, 300, ENV_; mip_gap = 0, threads = 1)

predicted(tasks, fleet, est) = online_predicted(tasks, fleet, 300, est, ENV_; mip_gap = 0, threads = 1)[1]

"""Independent continuous-time check: arrival, true duration, eligibility and all capacities."""
function check_continuous(sched, tasks, fleet)
    t = tasks[indexin(sched.task_id, tasks.task_id), :]
    @test sort(sched.task_id) == sort(tasks.task_id)
    @test all(sched.start .>= t.arrival .- 1e-6)
    @test all(abs.(sched.finish .- sched.start .- t.duration) .< 1e-6)
    for (i, m) in enumerate(sched.machine)
        f = fleet[findfirst(==(m), fleet.machine), :]
        @test t.gpu_type_spec[i] in ("", f.gpu_type)
    end
    for f in eachrow(fleet), (k, c) in zip([:gpu, :cpu, :mem], [:cap_gpu, :cap_cpu, :cap_mem])
        on = findall(==(f.machine), sched.machine)
        for i in on     # usage is piecewise constant and only rises at starts
            load = sum(t[j, k] for j in on if sched.start[j] <= sched.start[i] + 1e-9 < sched.finish[j]; init = 0.0)
            @test load <= f[c] + 1e-6
        end
    end
end

@testset "GPUScheduling" begin
    @testset "LP reproduces the notebook's HiGHS bounds" begin
        if isfile(joinpath(PROCESSED, "pilot_pool.csv"))
            tasks = read_tasks(joinpath(PROCESSED, "pilot_stress_compressed_10x.csv"))
            pool = read_fleet(joinpath(PROCESSED, "pilot_pool.csv"))
            notebook = [5147.731579, 3163.192105, 2517.402632, 2194.507895, 2007.402632]
            for (machines, bound) in enumerate(notebook)
                inst = slot_instance(tasks, pool[1:machines, :], 300)
                @test abs(solve_lp(inst, ENV_).lp_bound_s - bound) < 1e-3
            end
        else
            @info "skipped: run python scripts/export_pilot_instances.py first"
        end
    end

    @testset "MILP equals brute force ($horizon horizon)" for horizon in (:full, :tight)
        rng = StableRNG(7)
        better_than_incumbent = 0
        for trial in 0:39
            tasks, fleet = random_instance(rng, trial)
            inst = slot_instance(tasks, fleet, 300)
            s, start, machine = solve_milp(inst, ENV_; time_limit = 60, horizon, mip_gap = 0, threads = 1)
            @test s["milp_status"] == "optimal"
            @test abs(s["milp_obj_s"] - brute_force(inst)) < 1e-6
            lp = solve_lp(inst, ENV_).lp_bound_s
            @test lp <= s["milp_obj_s"] + 1e-6 <= s["incumbent_s"] + 2e-6
            better_than_incumbent += s["milp_obj_s"] < s["incumbent_s"] - 1e-6
        end
        @test better_than_incumbent > 0      # the solver does real work, not just the warm start
    end

    @testset "rolling horizon is feasible and never beats the offline MILP" begin
        rng = StableRNG(11)
        worse = 0
        for trial in 0:29
            tasks, fleet = random_instance(rng, trial)
            inst, start, _, _ = online(tasks, fleet)               # validated inside
            rh, off = continuous_flow(inst, start), offline(tasks, fleet)
            @test rh >= off - 1e-6
            worse += rh > off + 1e-6
        end
        @test worse > 0             # foresight helps on some instances, so this is not vacuous
    end

    @testset "rolling horizon equals offline when everything arrives at once" begin
        rng = StableRNG(12)
        for trial in 0:14
            tasks, fleet = random_instance(rng, trial)
            tasks.arrival .= 0.0
            inst, start, _, _ = online(tasks, fleet)
            @test abs(continuous_flow(inst, start) - offline(tasks, fleet)) < 1e-6
        end
    end

    @testset "rolling horizon never uses future arrivals" begin
        rng = StableRNG(13)
        for trial in 0:14
            tasks, fleet = random_instance(rng, trial)
            tasks.arrival = sort(float.(shuffle(rng, collect(0:60:1799))[1:nrow(tasks)]))
            cutoff = tasks.arrival[nrow(tasks) ÷ 2 + 1]            # first arrival we hide
            seen = tasks[tasks.arrival .< cutoff, :]
            ia, sa, ma, _ = online(tasks, fleet)
            ib, sb, mb, _ = online(seen, fleet)
            pos = Dict(id => i for (i, id) in enumerate(ia.tasks.task_id))
            for (i, id) in enumerate(ib.tasks.task_id)
                sb[i] * ib.D < cutoff || continue                   # decided before the cutoff
                @test (sa[pos[id]], ma[pos[id]]) == (sb[i], mb[i])
            end
        end
    end

    @testset "online MILP with predicted durations is feasible for any estimates" begin
        rng = StableRNG(21)
        for trial in 0:19
            tasks, fleet = random_instance(rng, trial)
            for est in (tasks.duration, tasks.duration .* exp.(randn(rng, nrow(tasks))),
                        fill(600.0, nrow(tasks)))
                check_continuous(predicted(tasks, fleet, est), tasks, fleet)
            end
        end
    end

    @testset "online MILP with predicted durations never uses future arrivals" begin
        rng = StableRNG(22)
        for trial in 0:14
            tasks, fleet = random_instance(rng, trial)
            tasks.arrival = sort(float.(shuffle(rng, collect(0:60:1799))[1:nrow(tasks)]))
            est = tasks.duration .* exp.(0.5 .* randn(rng, nrow(tasks)))
            cutoff = tasks.arrival[nrow(tasks) ÷ 2 + 1]
            keep = tasks.arrival .< cutoff
            a = predicted(tasks, fleet, est)
            b = predicted(tasks[keep, :], fleet, est[keep])
            for r in eachrow(b)
                r.start < cutoff || continue                       # decided before the cutoff
                ra = a[findfirst(==(r.task_id), a.task_id), :]
                @test (ra.start, ra.machine) == (r.start, r.machine)
            end
        end
    end

    @testset "shrinkage pulls estimates to their geometric mean" begin
        est = [60.0, 240.0, 960.0]
        @test shrink_estimates(est, 0.0) == est
        @test all(shrink_estimates(est, 1.0) .≈ 240.0)
        @test shrink_estimates(est, 0.5) ≈ [120.0, 240.0, 480.0]
    end
end
