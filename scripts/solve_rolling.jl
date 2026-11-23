# Rolling-horizon (online) MILP on the pilot instances: re-solve at every arrival with only the
# tasks submitted so far (true durations, as SJF-Oracle) and follow the plan until the next
# arrival; see src/rolling.jl.
#
# Usage (repo root):
#     julia --project=. scripts/solve_rolling.jl
#     julia --project=. scripts/solve_rolling.jl --machines 1 2 --slots 1
# Outputs:
#     results/rolling_solves.csv               solver statistics per (scenario, machines, slot)
#     results/raw/schedules/rh_<key>.csv       online schedules in continuous time (true durations)
#     results/raw/rh_epochs/<key>.csv          per-arrival solve statistics
using GPUScheduling
using Printf
include(joinpath(@__DIR__, "common.jl"))

const COLUMNS = ["key", "scenario", "tasks", "machines", "gpus", "slot_min", "epochs",
                 "rh_solve_total_s", "rh_solve_max_s", "rh_epochs_time_limited", "rh_max_queue",
                 "rh_max_vars", "rh_grid_obj_s", "wall_s"]

function main()
    opts = parse_options(Dict{String,Any}(
        "scenarios" => SCENARIOS, "machines" => [1, 2, 3, 4, 5], "slots" => [2.0, 1.0],
        "time-limit" => 60.0, "threads" => 8, "out" => joinpath(RESULTS, "rolling_solves.csv")))
    for sub in ["schedules", "rh_epochs"]
        mkpath(joinpath(RAW, sub))
    end
    out = opts["out"]
    rows = read_rows(out)
    done = Set(r["key"] for r in rows)
    pool = read_fleet(joinpath(PROCESSED, "pilot_pool.csv"))
    env = gurobi_env()

    for slot_min in sort(opts["slots"]; rev = true), machines in opts["machines"], scenario in opts["scenarios"]
        key = run_key(scenario, machines, slot_min)
        key in done && continue
        tasks = read_tasks(joinpath(PROCESSED, "pilot_$scenario.csv"))
        fleet = pool[1:machines, :]
        t0 = time()
        inst, start, machine, epochs = rolling_horizon(tasks, fleet, round(Int, slot_min * 60), env;
                                                       time_limit = opts["time-limit"],
                                                       threads = opts["threads"])
        wall = time() - t0
        CSV.write(joinpath(RAW, "schedules", "rh_$key.csv"),
                  schedule_frame(inst, start, machine; durations = Float64.(inst.tasks.duration)))
        CSV.write(joinpath(RAW, "rh_epochs", "$key.csv"), epochs)
        push!(rows, Dict{String,Any}(
            "key" => key, "scenario" => scenario, "tasks" => nrow(tasks), "machines" => machines,
            "gpus" => sum(fleet.cap_gpu), "slot_min" => slot_min, "epochs" => nrow(epochs),
            "rh_solve_total_s" => sum(epochs.runtime_s), "rh_solve_max_s" => maximum(epochs.runtime_s),
            "rh_epochs_time_limited" => count(!=("optimal"), epochs.status),
            "rh_max_queue" => maximum(epochs.free), "rh_max_vars" => maximum(epochs.vars),
            "rh_grid_obj_s" => grid_mean_flow(inst, start), "wall_s" => wall))
        write_rows(out, rows, COLUMNS)
        @printf("%s: %d re-solves in %.0fs, max %.1fs, online grid mean completion %.1f min\n", key,
                nrow(epochs), wall, maximum(epochs.runtime_s), grid_mean_flow(inst, start) / 60)
        flush(stdout)
    end
end

main()
