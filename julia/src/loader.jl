# loader.jl
using JSON3

struct SuperNode
    id::Int
    demand_kW::Float64
    cost_Wi::Float64
    prob_failure::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
end

struct ReducedEdge
    src::Int
    dst::Int
    capacity::Float64
    prob_failure::Float64
    is_always_closed::Bool  # ← ajouté : nécessaire dans recourse_RMN.jl
end

struct GridData
    nodes::Vector{SuperNode}
    edges::Vector{ReducedEdge}
    budget_R::Float64
    budget_H::Float64
    budget_SW::Float64
    # Coûts unitaires — nécessaires dans model_IMN.jl
    cost_unit_R::Vector{Float64}   # un coût par nœud
    cost_unit_H::Vector{Float64}   # un coût par arête
    cost_unit_SW::Vector{Float64}  # un coût par arête
end

function load_reduced_graph(filepath::String, b_R::Float64, b_H::Float64, b_SW::Float64)
    json_data = JSON3.read(read(filepath, String))

    nodes = [
        SuperNode(
            n.id,
            n.demand_kW,
            n.cost_Wi,
            n.prob_failure,
            n.has_bat_candidate,
            n.has_gen_candidate
        )
        for n in json_data.nodes
    ]

    edges = [
        ReducedEdge(
            e.src,
            e.dst,
            e.capacity,
            e.prob_failure,
            get(e, :is_always_closed, false)  # valeur par défaut false si absent du JSON
        )
        for e in json_data.edges
    ]

    # Coûts unitaires : lus depuis le JSON s'ils existent, sinon valeurs par défaut
    N = length(nodes)
    E = length(edges)

    cost_unit_R  = haskey(json_data, :cost_unit_R)  ? Float64.(json_data.cost_unit_R)  : fill(371.0, N)
    cost_unit_H  = haskey(json_data, :cost_unit_H)  ? Float64.(json_data.cost_unit_H)  : fill(1_000_000.0, E)
    cost_unit_SW = haskey(json_data, :cost_unit_SW) ? Float64.(json_data.cost_unit_SW) : fill(50_000.0, E)

    return GridData(nodes, edges, b_R, b_H, b_SW, cost_unit_R, cost_unit_H, cost_unit_SW)
end