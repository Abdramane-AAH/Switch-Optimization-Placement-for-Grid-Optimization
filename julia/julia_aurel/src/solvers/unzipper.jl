
"""
Étage 2 : Le Smart Unzipper (Optimisation Hiérarchique).
Désagrège la solution macroscopique en relançant Gurobi sur les sous-graphes isolés.
"""
function run_hierarchical_unzipping(macro_solution, super_nodes, nodes_df, edges_df, raw_scenarios)
    physical_investments = []
    
    # 1. On récupère les coûts SOTA sans coder de "Magic Numbers"
    dummy_data = GridData(SuperNode[], ReducedEdge[]) 
    cost_bat_kW = dummy_data.cost_bat_kW
    cost_gen_kW = dummy_data.cost_gen_kW

    for sn in super_nodes
        allocated_bat = get(macro_solution.x_R_bat, sn.id, 0.0)
        allocated_gen = get(macro_solution.x_R_gen, sn.id, 0.0)
        
        # S'il y a un investissement significatif sur ce Super-Nœud
        if allocated_bat > 0.1 || allocated_gen > 0.1
            println("Unzipping local : Super-Nœud $(sn.id) (Bat: $(round(allocated_bat, digits=1)) kW, Gen: $(round(allocated_gen, digits=1)) kW)")
            
            # --- A. Extraction du Sous-Graphe Physique (Les Nœuds) ---
            local_nodes = Vector{SuperNode}()
            local_to_phys = Dict{Int, Int}() # Dictionnaire pour la traduction inverse
            phys_to_local = Dict{Int, Int}()
            
            for (local_id, phys_id) in enumerate(sn.original_nodes)
                local_to_phys[local_id] = phys_id
                phys_to_local[phys_id] = local_id
                
                # On transforme le nœud physique en un mini Super-Nœud de taille 1
                push!(local_nodes, SuperNode(
                    local_id, 
                    [phys_id], # Sa "zone" ne contient que lui-même
                    nodes_df.is_root[phys_id] == 1,
                    nodes_df.demand_kW[phys_id],
                    nodes_df.cost_Wi[phys_id],
                    nodes_df.is_bat_candidate[phys_id] == 1,
                    nodes_df.is_gen_candidate[phys_id] == 1,
                    nodes_df.is_pv_candidate[phys_id] == 1,
                    nodes_df.max_pv_kW[phys_id]
                ))
            end
            
            # --- B. Extraction du Sous-Graphe Physique (Les Lignes Internes) ---
            local_edges = Vector{ReducedEdge}()
            valid_local_edges_mask = Int[] # L'index des lignes pour filtrer la tempête d'Abder
            
            for (i, row) in enumerate(eachrow(edges_df))
                # Si la source ET la cible de cette vraie ligne sont à l'intérieur de notre zone
                if haskey(phys_to_local, row.source) && haskey(phys_to_local, row.target)
                    push!(local_edges, ReducedEdge(
                        row.edge_id,
                        phys_to_local[row.source],
                        phys_to_local[row.target],
                        row.length_km,
                        row.capacity,
                        false # Pas de switchs à placer en intra-zone
                    ))
                    push!(valid_local_edges_mask, i)
                end
            end
            
            # --- C. Le Budget Local (La Contrainte de Gurobi) ---
            # Le solveur local ne peut dépenser QUE ce que le solveur macro lui a donné
            local_budget_R = (allocated_bat * cost_bat_kW) + (allocated_gen * cost_gen_kW)
            
            local_data = GridData(
                local_nodes, 
                local_edges, 
                budget_R = local_budget_R,
                budget_PV = 0.0 # On suppose que l'allocation PV est gérée ailleurs ou ignorée ici
            )
            
            # --- D. Projection des Tempêtes Locales ---
            # On recrée les zones (qui sont juste des listes d'un seul élément)
            local_zones = [[phys_id] for phys_id in sn.original_nodes]
            local_scenarios = project_scenarios(raw_scenarios, local_zones, valid_local_edges_mask)
            
            # --- E. La Résolution Hiérarchique ---
            local_solution = run_benders(local_data, local_scenarios, max_iter=30, tol=1e-3)
            
            # --- F. L'Extraction vers le JSON ---
            for local_id in 1:length(local_nodes)
                bat_val = get(local_solution.x_R_bat, local_id, 0.0)
                gen_val = get(local_solution.x_R_gen, local_id, 0.0)
                phys_id = local_to_phys[local_id]
                
                if bat_val > 0.1
                    push!(physical_investments, Dict(
                        "node_id" => phys_id,
                        "type" => "Battery",
                        "capacity_kW" => round(bat_val, digits=2)
                    ))
                end
                
                if gen_val > 0.1
                    push!(physical_investments, Dict(
                        "node_id" => phys_id,
                        "type" => "Generator",
                        "capacity_kW" => round(gen_val, digits=2)
                    ))
                end
            end
        end
    end
    
    return physical_investments
end
