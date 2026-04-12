"""
Étage 2 : Décompression Spatiale (Unzipping).
Prend les décisions d'investissement macroscopiques de Gurobi 
et résout un sous-problème d'allocation locale pour placer les ressources physiques.
"""
function unzip_solution(gurobi_macro_solution, super_nodes, nodes_df)
    # TODO: Isoler le sous-graphe du Super-Nœud
    # TODO: Lancer une optimisation locale sous contrainte du budget macro
    return physical_investments
end