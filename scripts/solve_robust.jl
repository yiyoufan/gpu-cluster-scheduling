# Robustness study: online MILP that plans with PREDICTED durations (src/online.jl).
#
# Usage (repo root, after scripts/make_estimates.py):
#     julia --project=. scripts/solve_robust.jl
#     julia --project=. scripts/solve_robust.jl --scenarios trace_lighter --machines 1 --estimates true predictor
#     julia --project=. scripts/solve_robust.jl --machines 1 --estimates predictor --pad 0.5 1 --pad-target fallback
#
# Safety margin (--pad a): plan with est x (1 + a). --pad-target all pads every task; fallback pads only
# tasks whose prediction had no group match (prediction_source != group+role+requests), i.e. the
# predictions that are known to be unreliable. The executed durations are always the true ones.
# Outputs:
#     results/robust_solves.csv                one row per (scenario, machines, slot, estimate, shrink, pad)
#     results/raw/robust/<key>.csv             continuous-time schedule (true durations)
#     results/raw/robust_epochs/<key>.csv      per-re-plan solve statistics
using GPUScheduling
using Printf
include(joinpath(@__DIR__, "common.jl"))

const COLUMNS = ["key", "scenario", "tasks", "machines", "gpus", "slot_min", "estimate", "shrink",
                 "pad", "pad_target",
                 "replans", "solve_total_s", "solve_max_s", "replans_time_limited", "max_waiting",
                 "wall_s"]

function main()
    opts = parse_options(Dict{String,Any}(
        "scenarios" => SCENARIOS, "machines" => [1, 2], "slots" => [1.0], "estimates" => String[],
        "shrink" => [0.0], "pad" => [0.0], "pad-target" => "all", "time-limit" => 10.0, "threads" => 8,
        "out" => joinpath(RESULTS, "robust_solves.csv")))
    for sub in ["robust", "robust_epochs"]
        mkpath(joinpath(RAW, sub))
    end
    out = opts["out"]
    rows = read_rows(out)
    done = Set(r["key"] for r in rows)
    pool = read_fleet(joinpath(PROCESSED, "pilot_pool.csv"))
    env = gurobi_env()

    for scenario in opts["scenarios"], machines in opts["machines"], slot_min in opts["slots"]
        tasks = read_tasks(joinpath(PROCESSED, "pilot_$scenario.csv"))
        estimates = CSV.read(joinpath(PROCESSED, "estimates_$scenario.csv"), DataFrame; stringtype = String)
        names_ = isempty(opts["estimates"]) ? setdiff(names(estimates), ["task_id"]) : opts["estimates"]
        fleet = pool[1:machines, :]
        target = opts["pad-target"]
        target in ("all", "fallback") || error("--pad-target must be all or fallback")
        padded = target == "all" ? trues(nrow(tasks)) : tasks.prediction_source .!= "group+role+requests"
        for name in names_, shrink in opts["shrink"], pad in opts["pad"]
            key = "$(run_key(scenario, machines, slot_min))_$(name)_k$(slot_label(shrink))" *
                  (pad > 0 ? "_p$(slot_label(pad))$(target[1])" : "")
            key in done && continue
            est = Float64.(estimates[indexin(tasks.task_id, estimates.task_id), name])
            est .*= 1 .+ pad .* padded                       # safety margin
            t0 = time()
            sched, epochs = online_predicted(tasks, fleet, round(Int, slot_min * 60), est, env;
                                             time_limit = opts["time-limit"], threads = opts["threads"],
                                             shrink)
            wall = time() - t0
            CSV.write(joinpath(RAW, "robust", "$key.csv"), sched)
            CSV.write(joinpath(RAW, "robust_epochs", "$key.csv"), epochs)
            flow = sum(sched.finish .- tasks.arrival[indexin(sched.task_id, tasks.task_id)]) / nrow(sched)
            push!(rows, Dict{String,Any}(
                "key" => key, "scenario" => scenario, "tasks" => nrow(tasks), "machines" => machines,
                "gpus" => sum(fleet.cap_gpu), "slot_min" => slot_min, "estimate" => name,
                "shrink" => shrink, "pad" => pad, "pad_target" => pad > 0 ? target : "none",
                "replans" => nrow(epochs),
                "solve_total_s" => sum(epochs.runtime_s), "solve_max_s" => maximum(epochs.runtime_s),
                "replans_time_limited" => count(!=("optimal"), epochs.status),
                "max_waiting" => maximum(epochs.waiting), "wall_s" => wall))
            write_rows(out, rows, COLUMNS)
            @printf("%s: %d re-plans in %.0fs (max %.1fs), mean completion %.1f min\n", key,
                    nrow(epochs), wall, maximum(epochs.runtime_s), flow / 60)
            flush(stdout)
        end
    end
end

main()
