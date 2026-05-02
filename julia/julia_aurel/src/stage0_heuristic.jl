using DataFrames, StatsBase, Distributed

"""
Étape 0.1 : Calcul de la base physique et financière.
Même logique qu'avant, on cherche les ponts et on valorise les boucles.
"""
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

"""
Mock-up de l'évaluation parallèle. 
C'est ici qu'on dois brancher l'appel au solveur E-DD-LP de Maxime.
"""
function evaluate_batch_parallel(configurations::Vector{Vector{Int}})
    # TODO : Remplacer par l'appel asynchrone (ex: pmap) vers les instances Gurobi
    # Pour l'instant, simule un coût aléatoire pour tester la boucle
    return [rand() * 1000000 for _ in 1:length(configurations)]
end

"""
Étage 0 : Moteur Évolutionnaire.
Génère G générations de k configurations. Met à jour les probabilités en fonction du Top 20%.
"""
function run_stage_0(nodes_df::DataFrame, edges_df::DataFrame; k=20, G=5, T_max=35, elite_ratio=0.20)
    
    # 1. Initialisation de la croyance (Scores de base)
    edges_df = calculate_edge_scores!(nodes_df, edges_df)
    N_edges = nrow(edges_df)
    
    # Les poids qui vont muter au fil des générations (ajout epsilon pour éviter les probas nulles)
    current_weights = Float64.(edges_df.score .+ 1e-6)
    
    best_overall_config = Int[]
    best_overall_cost = Inf
    
    elite_size = max(1, round(Int, elite_ratio * k))
    learning_rate = 3.0 # Facteur de multiplication pour les arêtes gagnantes
    
    println("Début du moteur évolutionnaire : $G générations de $k configurations.")
    
    for g in 1:G
        configurations = Vector{Vector{Int}}()
        
        # 2. Génération Parallèle (Le tirage)
        w = Weights(current_weights)
        for i in 1:k
            sampled_indices = sample(1:N_edges, w, min(T_max, N_edges), replace=false)
            push!(configurations, edges_df.edge_id[sampled_indices])
        end
        
        # 3. L'Évaluation Gurobi (Le goulot d'étranglement externalisé)
        # L'exécution doit bloquer ici le temps que les k serveurs finissent (env. 1 minute)
        costs = evaluate_batch_parallel(configurations)
        
        # 4. Le Tri et l'Extraction de l'Élite
        sorted_indices = sortperm(costs)
        elite_indices = sorted_indices[1:elite_size]
        elite_configs = configurations[elite_indices]
        
        # Mise à jour de la meilleure solution absolue
        generation_best_cost = costs[sorted_indices[1]]
        if generation_best_cost < best_overall_cost
            best_overall_cost = generation_best_cost
            best_overall_config = configurations[sorted_indices[1]]
        end
        
        println("Génération $g terminée. Meilleur coût local : $generation_best_cost")
        
        # 5. La Rétroaction (Mise à jour des probabilités)
        for config in elite_configs
            for edge_id in config
                # Trouver l'indice de l'arête et multiplier son poids
                idx = findfirst(==(edge_id), edges_df.edge_id)
                current_weights[idx] *= learning_rate
            end
        end
    end
    
    println("Convergence atteinte. Meilleur coût absolu : $best_overall_cost")
    return best_overall_config
end