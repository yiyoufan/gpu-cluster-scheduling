# Shared helpers for scripts/solve_milp.jl and scripts/solve_rolling.jl.
using CSV
using DataFrames

const ROOT = dirname(@__DIR__)
const PROCESSED = joinpath(ROOT, "data", "processed")
const RESULTS = joinpath(ROOT, "results")
const RAW = joinpath(RESULTS, "raw")
const SCENARIOS = ["trace_higher_load", "trace_lighter", "stress_compressed_10x"]

"""Parse `--name v1 v2 ...` options; each value is converted to the type of its default."""
function parse_options(defaults::Dict{String,Any}, argv = ARGS)
    given, name = Dict{String,Vector{String}}(), nothing
    for a in argv
        if startswith(a, "--")
            name = a[3:end]
            haskey(defaults, name) || error("unknown option --$name; known: $(join(keys(defaults), ", "))")
            given[name] = String[]
        else
            name === nothing && error("value $a before any --option")
            push!(given[name], a)
        end
    end
    opts = copy(defaults)
    for (name, vals) in given
        d = defaults[name]
        opts[name] = d isa Vector ? (eltype(d) <: AbstractString ? vals : parse.(eltype(d), vals)) :
                     d isa AbstractString ? only(vals) : parse(typeof(d), only(vals))
    end
    return opts
end

slot_label(x) = isinteger(x) ? string(Int(x)) : string(x)
run_key(scenario, machines, slot_min) = "$(scenario)_m$(machines)_s$(slot_label(slot_min))"

"""Rows written so far (as Dicts), so an interrupted batch resumes where it stopped."""
read_rows(path) = isfile(path) ?
    [Dict{String,Any}(string(c) => r[c] for c in propertynames(r)) for r in eachrow(CSV.read(path, DataFrame))] :
    Dict{String,Any}[]

function write_rows(path, rows, columns)
    extra = unique(k for r in rows for k in keys(r) if !(k in columns))
    cols = [columns; sort(extra)]
    CSV.write(path, DataFrame([c => [get(r, c, missing) for r in rows] for c in cols]))
end
