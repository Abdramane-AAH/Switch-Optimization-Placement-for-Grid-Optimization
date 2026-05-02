"""
Définition des structures de données fondamentales pour le graphe réduit.
"""

struct SuperNode
    id::Int
    original_nodes::Vector{Int}
    demand_kW::Float64
    cost_Wi::Float64
    prob_failure::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
end

# Structure pour recracher les arêtes du graphe réduit
struct ReducedEdge
    source_super::Int
    target_super::Int
    original_edge_id::Int
    prob_failure::Float64
end