"""
Étage 1 : Réducteur Topologique.
Prend le graphe physique et une liste d'arêtes candidates, 
et retourne un graphe réduit (SuperNodes) par composantes connexes.
"""

function reduce_topology(nodes_path::String, edges_path::String)

    # Chargement
    nodes_df = CSV.read(nodes_path, DataFrame)
    edges_df = CSV.read(edges_path, DataFrame)
    
    N = nrow(nodes_df)
    
    # --- ETAPE A : La Fracture ---
    g_fractured = SimpleGraph(N)
    for row in eachrow(edges_df)
        if row.is_switch_candidate == 0
            add_edge!(g_fractured, row.source, row.target)
        end
    end
    
    # --- ETAPE B : Extraction O(V+E) ---
    zones = connected_components(g_fractured)
    num_super_nodes = length(zones)
    println("Réduction : $N nœuds écrasés en $num_super_nodes Super-Nœuds.")
    
    # Création d'un mapping inverse ultra-rapide pour la reconnexion
    # node_to_supernode[5] = 2 signifie que le nœud physique 5 est dans le Super-Nœud 2
    node_to_supernode = zeros(Int, N)
    for (super_id, zone) in enumerate(zones)
        for node in zone
            node_to_supernode[node] = super_id
        end
    end
    
    # --- ETAPE C : Agrégation de la Physique ---
    # Transfert en vecteurs natifs pour vitesse d'accès maximale
    demands = nodes_df.demand_kW
    costs = nodes_df.cost_Wi
    bat_cands = nodes_df.is_bat_candidate
    gen_cands = nodes_df.is_gen_candidate
    
    super_nodes = Vector{SuperNode}(undef, num_super_nodes)
    
    for (super_id, zone) in enumerate(zones)
        total_demand = sum(demands[node] for node in zone)
        total_cost   = sum(costs[node] for node in zone)
        
        # S'il y a au moins un 1 dans la zone, la zone est candidate
        can_bat = any(bat_cands[node] == 1 for node in zone)
        can_gen = any(gen_cands[node] == 1 for node in zone)
        
        # Agrégation stochastique : Trouver les lignes 100% internes à cette zone
        # (Si source et target appartiennent au même super-nœud)
        prob_survival_zone = 1.0
        for row in eachrow(edges_df)
            if node_to_supernode[row.source] == super_id && node_to_supernode[row.target] == super_id
                prob_survival_zone *= (1.0 - row.prob_failure)
            end
        end
        prob_failure_zone = 1.0 - prob_survival_zone
        
        # Instanciation
        super_nodes[super_id] = SuperNode(
            super_id, zone, total_demand, total_cost, prob_failure_zone, can_bat, can_gen
        )
    end
    
    # --- ETAPE D : La Reconnexion (Graphe Réduit) ---
    reduced_edges = Vector{ReducedEdge}()
    
    for row in eachrow(edges_df)
        if row.is_switch_candidate == 1
            source_super = node_to_supernode[row.source]
            target_super = node_to_supernode[row.target]
            
            # On ne relie que si l'arête traverse deux zones distinctes
            if source_super != target_super
                push!(reduced_edges, ReducedEdge(
                    source_super, 
                    target_super, 
                    row.edge_id, 
                    row.prob_failure
                ))
            end
        end
    end
    
    return super_nodes, reduced_edges
end

# Exécution
# nodes, edges = reduce_topology("nodes.csv", "edges.csv")