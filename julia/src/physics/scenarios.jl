"""
Étage 0.5 : Projection Linéaire des Scénarios (Common Random Numbers).
Prend la matrice d'Abder (brute) et l'écrase sur la topologie fraîchement réduite.
"""
function project_scenarios(raw_scenarios, zones::Vector{Vector{Int}}, valid_edges_mask::Vector{Int})
    num_super_nodes = length(zones)
    reduced_scenarios = []
    
    for raw_scen in raw_scenarios
        super_demands = zeros(num_super_nodes)
        
        # 1. Écrasement Nodal : La demande du Super-Nœud est la somme des demandes 
        # des nœuds physiques qui le composent, multipliée par leur état de survie (0 ou 1).
        for (super_id, zone) in enumerate(zones)
            super_demands[super_id] = sum(
                raw_scen.node_demands_kW[node] * raw_scen.node_failures[node] 
                for node in zone
            )
        end
        
        # 2. Filtrage Arêtes : On ne conserve que les états de panne des arêtes 
        # qui ont été élevées au rang de ReducedEdge par la configuration actuelle.
        reduced_edge_failures = raw_scen.edge_failures[valid_edges_mask]
        
        # Le format exact attendu par le Subproblem de Maxime
        push!(reduced_scenarios, (
            node_status = super_demands, # Note : Maxime devra adapter recourse_RMN pour utiliser directement cette demande pondérée
            edge_status = reduced_edge_failures
        ))
    end
    
    return reduced_scenarios
end