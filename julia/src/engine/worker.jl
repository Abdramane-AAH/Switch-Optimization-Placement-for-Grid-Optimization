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

