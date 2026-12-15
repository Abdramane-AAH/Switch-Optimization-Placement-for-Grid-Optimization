using Graphs, DataFrames

"""
Étage 1 : Réducteur Topologique Déterministe.
100% en RAM. Zéro stochastique. Zéro lecture disque.
"""
function reduce_topology(nodes_df::DataFrame, edges_df::DataFrame, config_edge_ids::Vector{Int})
    N = nrow(nodes_df)
    g_fractured = SimpleGraph(N)
    
    # --- ETAPE A : La Fracture Guidée ---
    for row in eachrow(edges_df)
        # On relie les nœuds SI ET SEULEMENT SI l'heuristique n'a pas placé de switch ici.
        # Le switch agit comme un point de coupure potentiel.
        if !(row.edge_id in config_edge_ids)
            add_edge!(g_fractured, row.source, row.target)
        end
    end
    
    # --- ETAPE B : Extraction O(V+E) ---
    zones = connected_components(g_fractured)
    num_super_nodes = length(zones)
    
    node_to_supernode = zeros(Int, N)
    for (super_id, zone) in enumerate(zones)
        for node in zone
            node_to_supernode[node] = super_id
        end
    end
    
    # --- ETAPE C : Agrégation Physique Pure (SOTA Aligned) ---
    super_nodes = Vector{SuperNode}(undef, num_super_nodes)
    
    for (super_id, zone) in enumerate(zones)
        total_demand = sum(nodes_df.demand_kW[node] for node in zone)
        total_cost   = sum(nodes_df.cost_Wi[node] for node in zone)
        
        # Détection des propriétés physiques de la zone
        is_root = any(nodes_df.is_root[node] == 1 for node in zone)
        can_bat = any(nodes_df.is_bat_candidate[node] == 1 for node in zone)
        can_gen = any(nodes_df.is_gen_candidate[node] == 1 for node in zone)
        can_pv  = any(nodes_df.is_pv_candidate[node] == 1 for node in zone)
        max_pv  = sum(nodes_df.max_pv_kW[node] for node in zone)
        
        # Instanciation de la structure stricte (SANS probabilités)
        super_nodes[super_id] = SuperNode(
            super_id, is_root, total_demand, total_cost, 
            can_bat, can_gen, can_pv, max_pv
        )
    end
    
    # --- ETAPE D : La Reconnexion et le Masquage ---
    reduced_edges = Vector{ReducedEdge}()
    valid_edges_mask = Int[] # Liste des indices des arêtes survivantes
    
    for (i, row) in enumerate(eachrow(edges_df))
        # Si c'est une arête coupée par l'heuristique
        if row.edge_id in config_edge_ids
            source_super = node_to_supernode[row.source]
            target_super = node_to_supernode[row.target]
            
            # Et qu'elle traverse vraiment deux zones distinctes
            if source_super != target_super
                push!(reduced_edges, ReducedEdge(
                    source_super, 
                    target_super, 
                    row.length_km, 
                    row.capacity, 
                    true # has_switch_candidate implicite
                ))
                # On sauvegarde sa position (l'index de la ligne du DataFrame)
                # Cela permet à la projection stochastique de savoir quelle panne 
                # physique correspond à cette ReducedEdge.
                push!(valid_edges_mask, i)
            end
        end
    end
    
    # Renvoie les objets mathématiques ET les clés de traduction pour les scénarios
    return super_nodes, reduced_edges, zones, valid_edges_mask
end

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