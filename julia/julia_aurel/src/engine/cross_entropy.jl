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

function evaluate_batch_parallel(configurations::Vector{Vector{Int}}, nodes_df::DataFrame, edges_df::DataFrame, raw_scenarios)
    costs = pmap(config -> evaluate_single_configuration(config, nodes_df, edges_df, raw_scenarios), configurations)
    return [c == Inf ? 1e12 : c for c in costs]
end

# 2. Le Moteur Cross-Entropy (La boucle principale)
function run_cross_entropy(nodes_df::DataFrame, edges_df::DataFrame, raw_scenarios; k=20, G=5)
    println("Début de l'optimisation Cross-Entropy (G=$G, k=$k)")
    
    # Prétraitement : Calcul des scores initiaux pour guider la probabilité
    edges_df = calculate_edge_scores!(nodes_df, edges_df)
    
    # On ne cherche des switchs que sur les arêtes candidates
    candidate_edges = edges_df[edges_df.is_switch_candidate .== 1, :]
    num_candidates = nrow(candidate_edges)
    
    if num_candidates == 0
        println("Avertissement : Aucune arête n'est candidate pour un switch. Retour topologie nominale.")
        return Int[], nothing, nothing # La gestion de la solution nulle devra être gérée en aval
    end
    
    # 1. Initialisation de la loi de probabilité (Bernoulli)
    # On utilise les scores pour biaiser intelligemment la recherche initiale
    max_score = maximum(candidate_edges.score)
    min_score = minimum(candidate_edges.score)
    
    # Vecteur de probabilités : p[i] = probabilité de sélectionner le switch i
    # Si tous les scores sont égaux, p = 0.5 partout. Sinon on normalise entre 0.2 et 0.8
    p = if max_score > min_score
        0.2 .+ 0.6 .* ((candidate_edges.score .- min_score) ./ (max_score - min_score))
    else
        fill(0.5, num_candidates)
    end
    
    # Paramètre de sélection (Top 25%)
    rho = 0.25
    num_elites = max(1, round(Int, rho * k))
    
    best_config_ids = Int[]
    best_score = Inf
    
    for g in 1:G
        println("--- Génération $g / $G ---")
        
        # 2. Échantillonnage de k configurations topologiques
        samples = Vector{Vector{Int}}(undef, k)
        for i in 1:k
            current_config = Int[]
            for (j, prob) in enumerate(p)
                # Tirage de Bernoulli : On place le switch si rand() < p
                if rand() < prob
                    push!(current_config, candidate_edges.edge_id[j])
                end
            end
            samples[i] = current_config
        end
        
        # 3. Évaluation Distribuée via pmap (Appel strict à worker.jl)
        # Note : On passe directement les DataFrames, la sérialisation est gérée par Distributed
        costs = pmap(config -> evaluate_single_configuration(config, nodes_df, edges_df, raw_scenarios), samples)
        
        # Sécurité numérique : Remplacement des échecs de Benders (Inf) par une forte pénalité
        costs = [c == Inf ? 1e12 : c for c in costs]
        
        # 4. Sélection des Élites
        sorted_indices = sortperm(costs)
        elite_indices = sorted_indices[1:num_elites]
        elite_samples = samples[elite_indices]
        
        current_best_score = costs[elite_indices[1]]
        
        if current_best_score < best_score
            best_score = current_best_score
            best_config_ids = elite_samples[1]
        end
        
        println("Meilleur score itération $g : $(round(current_best_score, digits=2)) (Global: $(round(best_score, digits=2)))")
        
        # 5. Mise à jour des probabilités (Cross-Entropy Update)
        new_p = zeros(num_candidates)
        for elite_config in elite_samples
            for (j, edge_id) in enumerate(candidate_edges.edge_id)
                if edge_id in elite_config
                    new_p[j] += 1.0 / num_elites
                end
            end
        end
        
        # Lissage (Smoothing) pour empêcher p de se verrouiller à 0 ou 1 trop vite
        alpha = 0.8
        p = alpha * new_p + (1 - alpha) * p
        
        # Borne stricte de sécurité numérique
        p = clamp.(p, 0.05, 0.95)
    end
    
    println("✅ Cross-Entropy terminée.")
    
    # 6. Reconstitution Finale de l'objet mathématique
    # On rappelle le reducer UNE DERNIÈRE FOIS sur le Master node avec la meilleure config trouvée
    # pour extraire la structure de données que le reste du pipeline (Unzipper) attend.
    final_super_nodes, final_reduced_edges, zones, mask = reduce_topology(nodes_df, edges_df, best_config_ids)
    
    # Projection finale des scénarios pour avoir un objet complet à sauvegarder/utiliser
    final_scenarios = project_scenarios(raw_scenarios, zones, mask)
    
    # On exécute le Benders une dernière fois pour obtenir l'objet `solution` complet 
    # (qui contient x_bat, x_gen, etc., et pas seulement l'UB).
    final_data = GridData(final_super_nodes, final_reduced_edges)
    macro_solution = run_benders(final_data, final_scenarios, max_iter=50)
    
    return best_config_ids, macro_solution, final_super_nodes
end