using Distributed
using DataFrames, CSV, StatsBase, JSON3, Graphs

# =====================================================================
# 0. INITIALISATION DU CLUSTER (Isolation de la mémoire)
# =====================================================================

@everywhere begin
    using DataFrames, JSON3
    
    include("loader.jl")
    include("reducer.jl")
    include("model_IMN.jl")
    include("recourse_RMN.jl")
    # include("unzipper.jl") # À décommenter quand tu l'auras codé
    
    """
    Worker : Reçoit la configuration ET la matrice des scénarios physiques.
    """
    function evaluate_single_configuration(config::Vector{Int}, nodes_df::DataFrame, edges_df::DataFrame, raw_scenarios)
        
        # 1. Réduction topologique
        super_nodes, reduced_edges, zones, valid_edges_mask = reduce_topology(nodes_df, edges_df, config)
        
        # 2. Construction de l'objet mathématique
        data = GridData(
            super_nodes, reduced_edges)
        
        # 3. PROJECTION (Écrasement de la matrice de pannes sur la nouvelle topologie)
        scenarios = project_scenarios(raw_scenarios, zones, valid_edges_mask) 
        
        # 4. Évaluation MILP (Benders)
        solution = run_benders(data, scenarios, max_iter=30, tol=1e-3)
        
        return solution.UB
    end
end

# =====================================================================
# 1. GESTION DU PARALLÉLISME (File d'attente pmap)
# =====================================================================

function evaluate_batch_parallel(configurations::Vector{Vector{Int}}, nodes_df::DataFrame, edges_df::DataFrame, raw_scenarios)
    costs = pmap(config -> evaluate_single_configuration(config, nodes_df, edges_df, raw_scenarios), configurations)
    return [c == Inf ? 1e12 : c for c in costs]
end

# =====================================================================
# 2. HEURISTIQUE : INITIALISATION DES PROBABILITÉS
# =====================================================================

function calculate_edge_scores!(nodes_df::DataFrame, edges_df::DataFrame)
    N = nrow(nodes_df)
    g = SimpleGraph(N)
    
    for row in eachrow(edges_df)
        add_edge!(g, row.source, row.target)
    end
    
    node_value = nodes_df.demand_kW .* nodes_df.cost_Wi
    total_network_value = sum(node_value)
    scores = Float64[]
    
    for row in eachrow(edges_df)
        u, v = row.source, row.target
        rem_edge!(g, u, v)
        components = connected_components(g)
        
        if length(components) > 1
            comp_u = findfirst(c -> u in c, components)
            comp_v = findfirst(c -> v in c, components)
            W_u = sum(node_value[i] for i in components[comp_u])
            W_v = sum(node_value[i] for i in components[comp_v])
            push!(scores, min(W_u, W_v))
        else
            push!(scores, total_network_value)
        end
        add_edge!(g, u, v)
    end
    
    edges_df.score = scores
    return edges_df
end

# =====================================================================
# 3. EXPORTS ET UNZIPPER (Le Post-Processing Local)
# =====================================================================

function export_macro_solution(solution, super_nodes, config, filepath::String)
    output = Dict(
        "switch_configuration" => config,
        "expected_load_shed" => solution.UB,
        "investments" => Dict(
            "batteries_kW" => solution.x_R_bat,
            "generators_kW" => solution.x_R_gen,
            "hardening" => solution.x_H,
            "switches" => solution.x_SW
        ),
        "super_nodes_mapping" => Dict(
            sn.id => sn.original_nodes for sn in super_nodes
        )
    )
    open(filepath, "w") do f; JSON3.write(f, output); end
end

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
                        phys_to_local[row.source],
                        phys_to_local[row.target],
                        row.edge_id,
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
# =====================================================================
# 4. LE MOTEUR PRINCIPAL (ORCHESTRATEUR)
# =====================================================================

function run_stage_0(nodes_path::String, edges_path::String, scenarios_path::String; k=20, G=5, T_max=35, elite_ratio=0.20)
    
    # A. Chargement initial strict en RAM
    nodes_df = CSV.read(nodes_path, DataFrame)
    edges_df = CSV.read(edges_path, DataFrame)
    raw_scenarios = load_raw_scenarios(scenarios_path)
    
    edges_df = calculate_edge_scores!(nodes_df, edges_df)
    N_edges = nrow(edges_df)
    current_weights = Float64.(edges_df.score .+ 1e-6)
    
    best_overall_config = Int[]
    best_overall_cost = Inf
    elite_size = max(1, round(Int, elite_ratio * k))
    learning_rate = 3.0 
    
    println("Démarrage Phase 1 : $G gén, $k configs, $(nworkers()) workers.")
    
    # B. La Boucle de Recherche
    for g in 1:G
        configurations = Vector{Vector{Int}}()
        w = Weights(current_weights)
        
        for i in 1:k
            sampled_indices = sample(1:N_edges, w, min(T_max, N_edges), replace=false)
            push!(configurations, edges_df.edge_id[sampled_indices])
        end
        
        costs = evaluate_batch_parallel(configurations, nodes_df, edges_df, raw_scenarios)
        
        sorted_indices = sortperm(costs)
        elite_configs = configurations[sorted_indices[1:elite_size]]
        
        generation_best_cost = costs[sorted_indices[1]]
        if generation_best_cost < best_overall_cost
            best_overall_cost = generation_best_cost
            best_overall_config = configurations[sorted_indices[1]]
        end
        
        println("Génération $g terminée | Meilleur UB local : $generation_best_cost")
        
        for config in elite_configs
            for edge_id in config
                idx = findfirst(==(edge_id), edges_df.edge_id)
                current_weights[idx] *= learning_rate
            end
        end
    end
    
    println("Convergence atteinte. Coût macroscopique optimal : $best_overall_cost")
    
    # =========================================================
    # PHASE 2 : EXTRACTION FINALE ET UNZIPPING HIERARCHIQUE
    # =========================================================
    println("--- Re-calcul de la solution finale absolue ---")
    
    final_super_nodes, final_reduced_edges, final_zones, final_valid_edges = reduce_topology(nodes_df, edges_df, best_overall_config)
    final_data = GridData(final_super_nodes, final_reduced_edges)
    final_scenarios = project_scenarios(raw_scenarios, final_zones, final_valid_edges)
    
    final_solution = run_benders(final_data, final_scenarios, max_iter=50, tol=1e-4)
    
    export_path = "data/processed/optimal_macro_solution.json"
    export_macro_solution(final_solution, final_super_nodes, best_overall_config, export_path)
    println("Solution macroscopique exportée : $export_path")
    
    # --- Remplacement de l'appel Python par l'Unzipper Julia ---
    println("--- Lancement du Smart Unzipper (Optimisation Locale) ---")
    physical_plan = run_hierarchical_unzipping(final_solution, final_super_nodes, nodes_df, edges_df, raw_scenarios)
    
    # Sauvegarde du plan physique final
    physical_output_path = "data/final/physical_investment_plan.json"
    open(physical_output_path, "w") do f
        JSON3.write(f, physical_plan)
    end
    
    println("Exécution terminée. Plan d'investissement SOTA généré et sauvegardé dans $physical_output_path.")
    return best_overall_config
end