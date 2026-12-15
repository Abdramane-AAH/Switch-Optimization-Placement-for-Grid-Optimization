using Test
using DataFrames
include("C:\Micro-Grid\GridOptimization\julia\julia_aurel\src\stage0_heuristic.jl")

@testset "Validation Mathématique - Étage 0" begin
    # 1. État Initial : Création d'un micro-réseau déterministe
    nodes_df = DataFrame(
        node_id = [1, 2, 3],
        demand_kW = [10.0, 100.0, 50.0],
        cost_Wi = [1000.0, 1.0, 10.0] # Le nœud 1 est ultra-critique (Score: 10000)
    )

    edges_df = DataFrame(
        edge_id = [101, 102],
        source = [1, 2],
        target = [2, 3]
    )

    # 2. Exécution de la fonction
    configs, scored_edges = run_stage_0(nodes_df, edges_df, k=5, T_max=1, pool_size=2)

    # 3. Vérification des invariants (Assertions)
    @test length(configs) == 5
    @test length(configs[1]) == 1 # T_max = 1
    
    # Preuve logique : L'arête 101 isole le nœud 1 (valeur 10000)
    # L'arête 102 isole le nœud 3 (valeur 500)
    # Le score de l'arête 101 doit être strictement supérieur.
    score_101 = scored_edges[scored_edges.edge_id .== 101, :score][1]
    score_102 = scored_edges[scored_edges.edge_id .== 102, :score][1]
    
    @test score_101 > score_102
end