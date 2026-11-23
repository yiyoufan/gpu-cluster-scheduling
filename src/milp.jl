# Time-indexed MILP (proposal eqs. 1-4, unit weights) and its LP relaxation.
#
# Binary x[j,m,t] = 1 if task j starts on machine m at the start of slot t (slot length D).
#
#     min  (1/N) sum_{j,m,t} (D (t + q_j) - a_j) x[j,m,t]            mean completion from submission
#     s.t. sum_{m,t} x[j,m,t] = 1                                    each task starts once
#          sum_j d[j,k] sum_{s = t-q_j+1 .. t} x[j,m,s] <= C[m,k]    machine m, resource k, slot t
#          x binary
#
# Variables exist for eligible machines and starts r_j <= t <= L_j - q_j, where L_j is the latest
# completion slot considered for task j:
#
#   :full   L_j = max_i r_i + sum_i q_i (as in the notebook). Valid: an optimal schedule never
#           leaves the whole cluster idle after the last release, or shifting every later task
#           one slot earlier would improve it.
#   :tight  additionally L_j <= UB - sum_{i != j} (r_i + q_i), with UB = sum_i (t_i + q_i) of a
#           feasible incumbent. Any schedule at least as good as the incumbent satisfies this,
#           since every other task completes no earlier than r_i + q_i, so the optimum is never
#           cut off; the LP over the tightened model is still a valid lower bound.
#
# `fixed` tasks must start exactly at their release (the rolling horizon uses it for tasks
# that are already running).

"""Gurobi environment shared by all models: silent at start-up, with a memory limit (GB)."""
gurobi_env(; mem_limit_gb = 10.0) =
    Gurobi.Env(Dict{String,Any}("OutputFlag" => 0, "MemLimit" => float(mem_limit_gb)))

"""Latest completion slot L_j for every task (see the horizon notes above)."""
function latest_finish(inst::Instance, horizon, incumbent_start, fixed)
    r, q = inst.release, inst.q
    L = fill(maximum(r) + sum(q), length(r))
    if horizon == :tight
        incumbent_start === nothing && error(":tight horizon needs an incumbent")
        ub = sum(incumbent_start .+ q)
        lower = r .+ q
        L = min.(L, ub .- (sum(lower) .- lower))
        @assert all(L .>= r .+ q)
    end
    return ifelse.(fixed, r .+ q, L)
end

"""
    build_model(inst, env; integer, horizon, incumbent_start, fixed) -> NamedTuple

Builds the MILP (or its LP relaxation with `integer = false`) in JuMP on a Gurobi backend.
The returned `J, M, T` give task, machine and start slot of each variable `x[v]`.
"""
function build_model(inst::Instance, env; integer = true, horizon = :tight,
                     incumbent_start = nothing, fixed = falses(length(inst.q)))
    r, q, D, n = inst.release, inst.q, inst.D, length(inst.q)
    L = latest_finish(inst, horizon, incumbent_start, fixed)
    H = maximum(L)

    # Index the (task, machine, start) triples that get a variable.
    J, M, T = Int[], Int[], Int[]
    for j in 1:n, m in findall(inst.eligible[j, :]), t in r[j]:(L[j] - q[j])
        push!(J, j); push!(M, m); push!(T, t)
    end
    nv = length(J)
    cost = ((T .+ q[J]) .* D .- inst.arrival[J]) ./ n

    model = direct_model(Gurobi.Optimizer(env))
    if integer
        @variable(model, x[1:nv], Bin)
    else
        @variable(model, 0 <= x[1:nv] <= 1)
    end
    @objective(model, Min, sum(cost[v] * x[v] for v in 1:nv))

    # Each task starts exactly once.
    starts_of = [Int[] for _ in 1:n]
    for v in 1:nv
        push!(starts_of[J[v]], v)
    end
    @constraint(model, assign[j = 1:n], sum(x[v] for v in starts_of[j]) == 1)

    # Capacity of (machine m, resource k) in every slot t: a start x[v] at T[v] occupies slots
    # T[v] .. T[v]+q-1. Collect the nonzeros row-wise as a sparse matrix (column = row id).
    K = length(RESOURCES)
    row_id(m, k, t) = ((m - 1) * K + (k - 1)) * H + t + 1
    rows, vars, vals = Int[], Int[], Float64[]
    for v in 1:nv, k in 1:K
        d = inst.requests[J[v], k]
        d > 0 || continue
        for t in T[v]:(T[v] + q[J[v]] - 1)
            push!(rows, row_id(M[v], k, t)); push!(vars, v); push!(vals, d)
        end
    end
    byrow = sparse(vars, rows, vals, nv, size(inst.capacities, 1) * K * H)
    nrows = 0
    for (m, k, t) in Iterators.product(axes(inst.capacities, 1), 1:K, 0:(H - 1))
        col = row_id(m, k, t)
        span = nzrange(byrow, col)
        isempty(span) && continue
        vs, ds = rowvals(byrow)[span], nonzeros(byrow)[span]
        @constraint(model, sum(ds[i] * x[vs[i]] for i in eachindex(vs)) <= inst.capacities[m, k])
        nrows += 1
    end
    return (model = model, x = x, J = J, M = M, T = T, H = H, H_full = maximum(r) + sum(q),
            n_vars = nv, n_rows = n + nrows, nnz = nv + length(vals))
end

"""0/1 start vector of a grid schedule, in the model's variable order."""
function start_vector(built, start, machine)
    lookup = Dict((built.J[v], built.M[v], built.T[v]) => v for v in eachindex(built.J))
    vec = zeros(length(built.J))
    for j in eachindex(start)
        vec[lookup[(j, machine[j], start[j])]] = 1.0
    end
    return vec
end

"""Grid schedule (start slot, machine index per task) from a near-integral solution."""
function decode(built, inst, values)
    pick = findall(round.(values) .> 0.5)        # solvers return e.g. 1.0000000000000002
    @assert sort(built.J[pick]) == 1:length(inst.q) "Each task must start exactly once."
    start, machine = zeros(Int, length(inst.q)), zeros(Int, length(inst.q))
    start[built.J[pick]] .= built.T[pick]
    machine[built.J[pick]] .= built.M[pick]
    validate_grid(inst, start, machine)
    return start, machine
end

"""Set Gurobi parameters; log to `log_file` (if given) but never to the console."""
function configure!(model; params...)
    set_attribute(model, "LogToConsole", 0)
    set_attribute(model, "OutputFlag", 1)
    for (name, value) in params
        set_attribute(model, String(name), value)
    end
end

release_model!(built) = finalize(backend(built.model))

"""LP relaxation bound (mean completion, seconds)."""
function solve_lp(inst::Instance, env; horizon = :full, incumbent_start = nothing, log_file = "")
    build_s = @elapsed built = build_model(inst, env; integer = false, horizon, incumbent_start)
    configure!(built.model; LogFile = log_file)
    optimize!(built.model)
    @assert termination_status(built.model) == MOI.OPTIMAL
    out = (lp_bound_s = objective_value(built.model), lp_build_s = build_s,
           lp_solve_s = solve_time(built.model), lp_vars = built.n_vars, lp_horizon = built.H)
    release_model!(built)
    return out
end

"""
    solve_milp(inst, env; time_limit, ...) -> (summary, start, machine)

Solves the slotted MILP with the best serial schedule as incumbent (tight horizon) and warm
start. `start`/`machine` are `nothing` if no solution was found within the limits.
"""
function solve_milp(inst::Instance, env; time_limit, horizon = :tight, warm_start = true,
                    mip_gap = 1e-4, threads = 0, seed = 0, log_file = "")
    policy, inc_start, inc_machine = best_incumbent(inst)
    build_s = @elapsed built = build_model(inst, env; integer = true, horizon,
                                           incumbent_start = inc_start)
    model = built.model
    warm_start && set_start_value.(built.x, start_vector(built, inc_start, inc_machine))
    configure!(model; TimeLimit = float(time_limit), MIPGap = float(mip_gap), Threads = threads,
               Seed = seed, LogFile = log_file)
    optimize!(model)
    status = termination_status(model)
    summary = Dict{String,Any}(
        "milp_status" => status == MOI.OPTIMAL ? "optimal" :
                         status == MOI.TIME_LIMIT ? "time_limit" : string(status),
        "milp_obj_s" => NaN, "milp_bound_s" => objective_bound(model), "milp_gap" => NaN,
        "milp_runtime_s" => solve_time(model), "milp_nodes" => MOI.get(model, MOI.NodeCount()),
        "milp_build_s" => build_s, "milp_vars" => built.n_vars, "milp_rows" => built.n_rows,
        "milp_nnz" => built.nnz, "horizon_full" => built.H_full, "horizon_used" => built.H,
        "warm_start_policy" => policy, "incumbent_s" => grid_mean_flow(inst, inc_start))
    start = machine = nothing
    if result_count(model) > 0
        start, machine = decode(built, inst, value.(built.x))
        # Gurobi's objective includes integrality tolerances (x within ~1e-5 of 0/1), so it can
        # differ from the rounded schedule's value by a few milliseconds. Two different schedules
        # differ by at least D/N seconds, so a tenth of that still proves decoding is right.
        obj = grid_mean_flow(inst, start)
        @assert isapprox(obj, objective_value(model); atol = 0.1 * inst.D / length(inst.q))
        summary["milp_obj_s"], summary["milp_gap"] = obj, relative_gap(model)
    end
    release_model!(built)
    return summary, start, machine
end
