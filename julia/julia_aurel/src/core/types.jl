"""
Définition des structures de données fondamentales pour l'architecture en RAM.
Zéro stochastique, 100% topologie et géométrie.
"""

struct SuperNode
    id::Int
    original_nodes::Vector{Int} # VITAL : Le mapping pour l'Unzipper
    is_root::Bool
    demand_kW::Float64
    cost_Wi::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
    has_pv_candidate::Bool
    max_pv_kW::Float64
end

struct ReducedEdge
    source::Int  # Remplace source_super pour matcher avec le reste du code
    target::Int  # Remplace target_super
    original_edge_id::Int
    length_km::Float64
    capacity::Float64
    has_switch_candidate::Bool
end

# Le conteneur macroscopique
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

# ==========================================
"""
Permet d'instancier un GridData uniquement avec la topologie.
Les coûts et budgets sont injectés automatiquement avec les valeurs SOTA.
"""
function GridData(
    nodes::Vector{SuperNode}, 
    edges::Vector{ReducedEdge}; # Le point-virgule sépare les arguments obligatoires des arguments optionnels
    budget_R::Float64 = 1_000_000.0,
    budget_PV::Float64 = 250_000.0,
    cost_bat_kW::Float64 = 371.0,
    cost_bat_kWh::Float64 = 185.0,
    cost_gen_kW::Float64 = 2240.0,
    cost_switch::Float64 = 50_000.0,
    cost_harden_km::Float64 = 1_000_000.0
)
    # Appelle la vraie structure en dessous
    return GridData(
        nodes, edges, 
        budget_R, budget_PV, 
        cost_bat_kW, cost_bat_kWh, cost_gen_kW, 
        cost_switch, cost_harden_km
    )
end

# Le conteneur d'aléas (Ce que tu reçois d'Abder)
struct RawScenario
    node_failures::Vector{Float64} # 1.0 = Survie, 0.0 = Panne
    edge_failures::Vector{Float64}
    node_demands_kW::Vector{Float64}
    # pv_factors::Vector{Float64} # À décommenter si le solaire est variable
end