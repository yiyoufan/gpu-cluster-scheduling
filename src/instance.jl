# Instances on a slot grid, feasible list schedules, and an independent grid feasibility check.

"""Task table from `data/processed/pilot_*.csv`; an empty GPU-type spec means "any type"."""
function read_tasks(path)
    tasks = CSV.read(path, DataFrame; stringtype = String)
    tasks.task_id = String.(tasks.task_id)
    tasks.gpu_type_spec = [ismissing(s) ? "" : String(s) for s in tasks.gpu_type_spec]
    return tasks
end

"""Machine pool from `data/processed/pilot_pool.csv`, sorted by machine id (as in the notebook)."""
read_fleet(path) = sort!(CSV.read(path, DataFrame; stringtype = String), :machine)

"""
One instance rounded onto a grid of `D`-second slots (same rounding as the notebook):
release r_j = ceil(a_j / D), duration q_j = max(1, ceil(p_j / D)) slots.

`arrival` is the submission time used in the objective. Variables exist only for eligible
machines: the GPU type is allowed and the whole request fits the machine.
"""
struct Instance
    tasks::DataFrame             # sorted by (arrival, task_id)
    fleet::DataFrame
    D::Int
    arrival::Vector{Float64}
    release::Vector{Int}
    q::Vector{Int}
    eligible::Matrix{Bool}       # task x machine
    requests::Matrix{Float64}    # task x resource (gpu, cpu, mem)
    capacities::Matrix{Float64}  # machine x resource
end

function eligibility(tasks, fleet)
    req = Matrix{Float64}(tasks[:, RESOURCES])
    cap = Matrix{Float64}(fleet[:, CAPACITIES])
    spec = tasks.gpu_type_spec
    return [(spec[j] == "" || spec[j] == fleet.gpu_type[m]) &&
            all(req[j, k] <= cap[m, k] + EPS for k in eachindex(RESOURCES))
            for j in 1:nrow(tasks), m in 1:nrow(fleet)]
end

function slot_instance(tasks, fleet, D::Integer)
    t = sort(tasks, [:arrival, :task_id])
    a = Float64.(t.arrival)
    release = ceil.(Int, a ./ D)
    q = max.(1, ceil.(Int, Float64.(t.duration) ./ D))
    return Instance(t, fleet, D, a, release, q, eligibility(t, fleet),
                    Matrix{Float64}(t[:, RESOURCES]), Matrix{Float64}(fleet[:, CAPACITIES]))
end

"""Mean flow time (completion - submission, seconds) of a grid schedule."""
grid_mean_flow(inst, start) = sum((start .+ inst.q) .* inst.D .- inst.arrival) / length(start)

"""
    serial_schedule(inst, order, fixed) -> (start, machine)

Feasible grid schedule by serial list scheduling: tasks in `fixed` start exactly at their
release on their only eligible machine; then each other task, in `order`, starts at the
earliest slot (first machine on ties) where it fits for q consecutive slots. Every task fits
alone on an eligible machine, so the schedule never needs more than max(r) + sum(q) slots.
"""
function serial_schedule(inst::Instance, order, fixed = falses(length(inst.q)))
    r, q, req, cap = inst.release, inst.q, inst.requests, inst.capacities
    t0 = minimum(r)
    H = maximum(r) - t0 + sum(q) + 1
    usage = zeros(size(cap, 1), H, size(req, 2))
    start, machine = fill(-1, length(r)), fill(-1, length(r))
    for j in [findall(fixed); [j for j in order if !fixed[j]]]
        best_s, best_m = typemax(Int), 0
        for m in findall(inst.eligible[j, :])
            fits = [all(usage[m, t, k] + req[j, k] <= cap[m, k] + EPS for k in axes(req, 2)) for t in 1:H]
            blocked = [0; cumsum(.!fits)]
            last_start = fixed[j] ? r[j] - t0 : H - q[j]
            for s in (r[j] - t0):last_start        # s is 0-based offset from t0
                if blocked[s + q[j] + 1] == blocked[s + 1]
                    s < best_s && ((best_s, best_m) = (s, m))
                    break
                end
            end
        end
        best_m > 0 || error("Task $(inst.tasks.task_id[j]) does not fit at its release.")
        usage[best_m, (best_s + 1):(best_s + q[j]), :] .+= req[j:j, :]
        start[j], machine[j] = best_s + t0, best_m
    end
    return start, machine
end

"""Best of SJF and FIFO serial schedules (ties broken by `key`, then index)."""
function best_incumbent(inst::Instance, fixed = falses(length(inst.q)); key = inst.arrival)
    n = length(inst.q)
    orders = ["SJF-serial" => sortperm(1:n; by = j -> (inst.q[j], key[j], j)),
              "FIFO-serial" => sortperm(1:n; by = j -> (key[j], j))]
    candidates = [(name, serial_schedule(inst, order, fixed)...) for (name, order) in orders]
    name, start, machine = candidates[argmin([sum(c[2] .+ inst.q) for c in candidates])]
    return name, start, machine
end

"""Independent check that a grid schedule respects releases, eligibility and capacities."""
function validate_grid(inst::Instance, start, machine)
    n, q = length(inst.q), inst.q
    @assert length(start) == n && length(machine) == n
    @assert all(start .>= inst.release) "A task starts before its release slot."
    @assert all(inst.eligible[j, machine[j]] for j in 1:n) "A task is on an ineligible machine."
    t0, H = minimum(start), maximum(start .+ q)
    usage = zeros(size(inst.capacities, 1), H - t0, length(RESOURCES))
    for j in 1:n
        usage[machine[j], (start[j] - t0 + 1):(start[j] - t0 + q[j]), :] .+= inst.requests[j:j, :]
    end
    for m in axes(usage, 1), k in axes(usage, 3)
        @assert all(usage[m, :, k] .<= inst.capacities[m, k] + 1e-6) "Capacity exceeded."
    end
    return true
end

"""Schedule table in seconds, in the format the Python evaluation reads.
`finish` is on the grid (start + q*D) unless `durations` (true seconds) is given."""
function schedule_frame(inst::Instance, start, machine; durations = nothing)
    s = start .* float(inst.D)
    finish = durations === nothing ? (start .+ inst.q) .* float(inst.D) : s .+ durations
    return DataFrame(task_id = inst.tasks.task_id, machine = inst.fleet.machine[machine],
                     start = s, finish = finish)
end
