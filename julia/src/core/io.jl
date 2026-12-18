"""
I/O module: disk ingestion (CSV/JSON) and solution export.
"""

function load_nodes(path::String)::DataFrame
    isfile(path) || error("Nodes file not found: $path")
    return CSV.read(path, DataFrame)
end

function load_edges(path::String)::DataFrame
    isfile(path) || error("Edges file not found: $path")
    return CSV.read(path, DataFrame)
end

function _extract_json_vector(obj, primary::Symbol, fallback::Symbol; default::Vector{Float64} = Float64[])
    if haskey(obj, primary)
        return Vector{Float64}(obj[primary])
    elseif haskey(obj, fallback)
        return Vector{Float64}(obj[fallback])
    else
        return copy(default)
    end
end

"""
Load stochastic outage scenarios from JSON into typed `Vector{RawScenario}`.
Supports both `node_status`/`edge_status` and legacy `node_failures`/`edge_failures` keys.
"""
function load_raw_scenarios(filepath::String)::Vector{RawScenario}
    isfile(filepath) || error("Scenarios file not found: $filepath")
    parsed_data = JSON3.read(read(filepath, String))
    K = length(parsed_data)
    scenarios = Vector{RawScenario}(undef, K)

    for i in 1:K
        scen = parsed_data[i]
        n_status = _extract_json_vector(scen, :node_status, :node_failures)
        e_status = _extract_json_vector(scen, :edge_status, :edge_failures)
        n_demands = haskey(scen, :node_demands_kW) ? Vector{Float64}(scen[:node_demands_kW]) : Float64[]
        scenarios[i] = RawScenario(n_status, e_status, n_demands)
    end

    return scenarios
end

function _ensure_parent_dir(filepath::String)
    dir = dirname(filepath)
    if !isempty(dir) && !isdir(dir)
        mkpath(dir)
    end
end

"""
Export Stage-1 macro optimization solution and super-node mapping to JSON.
"""
function export_macro_solution(solution, super_nodes, config, filepath::String)
    investments = Dict{String, Any}(
        "batteries_kW"  => solution.x_R_bat,
        "generators_kW" => solution.x_R_gen,
        "hardening"     => solution.x_H
    )
    if hasproperty(solution, :x_R_batE)
        investments["batteries_kWh"] = solution.x_R_batE
    end
    if hasproperty(solution, :x_R_pv)
        investments["pv_kW"] = solution.x_R_pv
    end
    if hasproperty(solution, :x_SW_src) && hasproperty(solution, :x_SW_dst)
        investments["switches_src"] = solution.x_SW_src
        investments["switches_dst"] = solution.x_SW_dst
    elseif hasproperty(solution, :x_SW)
        investments["switches"] = solution.x_SW
    end

    output = Dict{String, Any}(
        "switch_configuration" => config,
        "expected_load_shed"   => solution.UB,
        "lower_bound"          => hasproperty(solution, :LB) ? solution.LB : solution.UB,
        "investments"          => investments,
        "super_nodes_mapping"  => Dict(sn.id => sn.original_nodes for sn in super_nodes)
    )

    _ensure_parent_dir(filepath)
    open(filepath, "w") do f
        JSON3.write(f, output)
    end
    return filepath
end

"""
Export final physical-level investment plan to JSON.
"""
function export_physical_plan(plan, filepath::String)
    _ensure_parent_dir(filepath)
    open(filepath, "w") do f
        JSON3.write(f, plan)
    end
    return filepath
end