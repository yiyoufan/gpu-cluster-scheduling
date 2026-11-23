# Offline MILP + LP bound on the pilot instances (resumable; one CSV row per run).
#
# Usage (repo root):
#     julia --project=. scripts/solve_milp.jl                                  # full grid
#     julia --project=. scripts/solve_milp.jl --time-limit 60 --slots 5 15 --machines 1 2
# Outputs:
#     results/milp_solves.csv              solver statistics per (scenario, machines, slot)
#     results/raw/schedules/<key>.csv      optimized grid schedules  (read by scripts/evaluate_milp.py)
#     results/raw/logs/<key>.log           Gurobi logs
# Resumable: rerun the same command after an interruption and it skips finished runs. A run that
# was cut off is retried once; one that kills the process twice (e.g. out of memory) is recorded
# as "crashed".
using GPUScheduling
using Printf
include(joinpath(@__DIR__, "common.jl"))

const COLUMNS = ["key", "scenario", "tasks", "machines", "gpus", "slot_min", "est_vars", "est_nnz",
                 "lp_bound_s", "lp_build_s", "lp_solve_s", "lp_vars", "lp_horizon", "milp_status",
                 "milp_obj_s", "milp_bound_s", "milp_gap", "milp_runtime_s", "milp_nodes",
                 "milp_build_s", "milp_vars", "milp_rows", "milp_nnz", "horizon_full",
                 "horizon_used", "warm_start_policy", "incumbent_s", "wall_s"]

"""Variables and nonzeros of the :tight model, without building it."""
function estimate_size(inst, incumbent_start)
    r, q = inst.release, inst.q
    lower = r .+ q
    latest = min.(maximum(r) + sum(q), sum(incumbent_start .+ q) .- (sum(lower) .- lower))
    starts = max.(latest .- q .- r .+ 1, 0) .* vec(sum(inst.eligible; dims = 2))
    nres = vec(sum(inst.requests .> 0; dims = 2))
    return sum(starts), sum(starts .* q .* nres) + sum(starts)
end

function run_one(key, scenario, tasks, fleet, slot_s, opts, env)
    row = Dict{String,Any}("key" => key, "scenario" => scenario, "tasks" => nrow(tasks),
                           "machines" => nrow(fleet), "gpus" => sum(fleet.cap_gpu),
                           "slot_min" => slot_s / 60)
    inst = slot_instance(tasks, fleet, slot_s)
    _, inc_start, _ = best_incumbent(inst)
    row["est_vars"], row["est_nnz"] = estimate_size(inst, inc_start)
    if row["est_nnz"] > opts["max-nnz"]
        row["milp_status"] = "skipped_size"
        return row
    end
    lp = solve_lp(inst, env; horizon = :tight, incumbent_start = inc_start)
    merge!(row, Dict(string(k) => v for (k, v) in pairs(lp)))
    summary, start, machine = solve_milp(inst, env; time_limit = opts["time-limit"],
                                         threads = opts["threads"],
                                         log_file = joinpath(RAW, "logs", "$key.log"))
    merge!(row, summary)
    start === nothing || CSV.write(joinpath(RAW, "schedules", "$key.csv"), schedule_frame(inst, start, machine))
    return row
end

function main()
    opts = parse_options(Dict{String,Any}(
        "scenarios" => SCENARIOS, "machines" => [1, 2, 3, 4, 5], "slots" => [15.0, 10.0, 5.0, 2.0, 1.0],
        "time-limit" => 600.0, "threads" => 8, "max-nnz" => 40e6, "mem-limit-gb" => 10.0,
        "out" => joinpath(RESULTS, "milp_solves.csv")))
    for sub in ["logs", "schedules", "progress"]
        mkpath(joinpath(RAW, sub))
    end
    out = opts["out"]
    rows = read_rows(out)
    done = Set(r["key"] for r in rows)
    pool = read_fleet(joinpath(PROCESSED, "pilot_pool.csv"))
    env = gurobi_env(; mem_limit_gb = opts["mem-limit-gb"])

    plan = [(sc, m, s) for s in sort(opts["slots"]; rev = true) for m in opts["machines"] for sc in opts["scenarios"]]
    for (i, (scenario, machines, slot_min)) in enumerate(plan)
        key = run_key(scenario, machines, slot_min)
        key in done && continue
        # The marker counts attempts that never finished: an interrupted run (laptop asleep,
        # process killed) is retried once; a run that dies twice (e.g. out of memory) is skipped.
        marker = joinpath(RAW, "progress", "$key.started")
        attempts = isfile(marker) ? parse(Int, strip(read(marker, String))) : 0
        if attempts >= 2
            push!(rows, Dict{String,Any}("key" => key, "scenario" => scenario, "machines" => machines,
                                         "slot_min" => slot_min, "milp_status" => "crashed"))
            write_rows(out, rows, COLUMNS)
            rm(marker)
            println("[$i/$(length(plan))] $key: died twice; recorded as crashed and skipped")
            continue
        end
        write(marker, string(attempts + 1))
        tasks = read_tasks(joinpath(PROCESSED, "pilot_$scenario.csv"))
        t0 = time()
        row = try
            run_one(key, scenario, tasks, pool[1:machines, :], round(Int, slot_min * 60), opts, env)
        catch err         # keep the batch going; record what failed
            @error "run $key failed" exception = (err, catch_backtrace())
            Dict{String,Any}("key" => key, "scenario" => scenario, "machines" => machines,
                             "slot_min" => slot_min, "milp_status" => first("error: $(sprint(showerror, err))", 300))
        end
        row["wall_s"] = time() - t0
        push!(rows, row)
        write_rows(out, rows, COLUMNS)
        rm(marker)
        obj = get(row, "milp_obj_s", NaN)
        @printf("[%d/%d] %s: %s in %.0fs | MILP (grid) %s min\n", i, length(plan), key,
                row["milp_status"], row["wall_s"], obj isa Real && isfinite(obj) ? @sprintf("%.1f", obj / 60) : "-")
        flush(stdout)
    end
end

main()
