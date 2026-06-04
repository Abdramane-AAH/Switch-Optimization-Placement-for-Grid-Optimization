# src/loader.jl
using JSON3

# Module Loader : Ne contient AUCUNE définition de type.
# Il instancie les objets définis dans types.jl.

function load_reduced_graph(filepath::String)
    json_data = JSON3.read(read(filepath, String))
    
    # 1. Instanciation stricte selon types.jl (avec les IDs originaux)
    nodes = [SuperNode(
        n.id,
        Vector{Int}(n.original_nodes), # Critique pour l'Unzipper
        n.is_root,
        n.demand_kW,
        n.cost_Wi,
        n.has_bat_candidate,
        n.has_gen_candidate,
        n.has_pv_candidate,
        n.max_pv_kW
    ) for n in json_data.nodes]
    
    # 2. Instanciation stricte selon types.jl (avec l'edge_id en premier)
    edges = [ReducedEdge(
        e.edge_id, # Critique pour le mapping stochastique
        e.src,
        e.dst,
        e.length_km,
        e.capacity,
        e.has_switch_candidate
    ) for e in json_data.edges]
    
    # 3. Les VRAIES valeurs SOTA de la Table 7 du papier
    return GridData(
        nodes,
        edges,
        json_data.budget_R,
        json_data.budget_PV,
        371.0,       # cost_bat_kW
        185.0,       # cost_bat_kWh (Corrigé selon Table 7)
        2240.0,      # cost_gen_kW (Corrigé selon Table 7)
        50000.0,     # cost_switch
        1000000.0    # cost_harden_mile
    )
end

function load_scenarios(filepath::String)
    return JSON3.read(read(filepath, String))
end