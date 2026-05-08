using JSON3

struct SuperNode
    id::Int
    is_root::Bool
    demand_kW::Float64
    cost_Wi::Float64
    prob_failure::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
    has_pv_candidate::Bool
    max_pv_kW::Float64
end

struct ReducedEdge
    src::Int
    dst::Int
    length_km::Float64
    capacity::Float64
    prob_failure::Float64
    has_switch_candidate::Bool
end

struct GridData
    nodes::Vector{SuperNode}
    edges::Vector{ReducedEdge}
    budget_R::Float64
    budget_PV::Float64
    cost_bat_kW::Float64
    cost_bat_kWh::Float64
    cost_gen_kW::Float64
    cost_switch::Float64
    cost_harden_km::Float64
end

function load_reduced_graph(filepath::String)
    json_data = JSON3.read(read(filepath, String))
    
    nodes = [SuperNode(n.id, n.is_root, n.demand_kW, n.cost_Wi, n.prob_failure,
                       n.has_bat_candidate, n.has_gen_candidate, 
                       n.has_pv_candidate, n.max_pv_kW) for n in json_data.nodes]
    
    edges = [ReducedEdge(e.src, e.dst, e.length_km, e.capacity, e.prob_failure,
                         e.has_switch_candidate) for e in json_data.edges]

    return GridData(nodes, edges, json_data.budget_R, json_data.budget_PV,
                    371.0, 500.0, 200.0, 50000.0, 1000000.0) # Valeurs SOTA
end

function load_scenarios(filepath::String)
    return JSON3.read(read(filepath, String))
end