"""
Time-indexed MILP for GPU-cluster scheduling (15.C57 term project), in JuMP + Gurobi.

  * `instance.jl`: read the pilot CSVs, round an instance onto a slot grid, simple feasible
                   schedules (serial list scheduling) used as incumbents and warm starts
  * `milp.jl`:     the time-indexed MILP and its LP relaxation (proposal eqs. 1-4)
  * `rolling.jl`:  the online (rolling-horizon) version that re-solves at every arrival
  * `online.jl`:   online version that plans with PREDICTED durations (robustness study)

Data preparation, the FIFO/SJF event simulator, continuous-time evaluation and figures stay in
Python (`src/simulator.py`, `scripts/evaluate_milp.py`); the two sides exchange schedules as CSV.
"""
module GPUScheduling

using CSV
using DataFrames
using Gurobi
using JuMP
using Printf
using SparseArrays

export Instance, read_tasks, read_fleet, slot_instance, serial_schedule, best_incumbent,
       validate_grid, grid_mean_flow, gurobi_env, build_model, solve_lp, solve_milp,
       rolling_horizon, schedule_frame, online_predicted, shrink_estimates

const RESOURCES = [:gpu, :cpu, :mem]
const CAPACITIES = [:cap_gpu, :cap_cpu, :cap_mem]
const EPS = 1e-8

include("instance.jl")
include("milp.jl")
include("rolling.jl")
include("online.jl")

end
