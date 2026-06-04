# types.jl

struct SuperNode
    id::Int
    original_nodes::Vector{Int} # Indispensable pour le désarchivage
    is_root::Bool
    demand_kW::Float64
    cost_Wi::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
    has_pv_candidate::Bool
    max_pv_kW::Float64
end

struct ReducedEdge
    edge_id::Int                # Indispensable pour l'intégration stochastique
    src::Int
    dst::Int
    length_km::Float64
    capacity::Float64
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