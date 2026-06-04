using Test
using DataFrames
using Graphs
using Distributed

# 1. Importation du code source à tester
include("../../src/engine/cross_entropy.jl")

# 2. Le "Mock" Absolu : On simule le solveur lourd de Maxime
# Pour tester la parallélisation sans Gurobi, on redéfinit une fausse fonction d'évaluation
# directement dans l'espace de nom (namespace) du test.
function evaluate_single_configuration(config, nodes_df, edges_df, raw_scenarios)
    # Règle factice : 
    # - Si la config est vide [0,0,0], ça pète (Inf).
    # - Si la config est pleine [1,1,1], ça coûte 500.
    # - Sinon, ça coûte 1000.
    if sum(config) == 0
        return Inf
    elseif sum(config) == length(config)
        return 500.0
    else
        return 1000.0
    end
end

@testset "Module ENGINE : Tests Cross-Entropy" begin

    @testset "Calcul des Scores d'Arêtes (Théorie des Graphes)" begin
        # ARRANGE : Création d'un graphe miniature en RAM
        # 3 Nœuds avec des valeurs (Demande * Coût) très distinctes
        nodes = DataFrame(
            id = [1, 2, 3],
            demand_kW = [10.0, 20.0, 30.0],
            cost_Wi = [1.0, 1.0, 1.0] # Valeurs : N1=10, N2=20, N3=30. Total = 60.
        )

        # Cas A : Réseau en Ligne (Arbre) -> 1 -- 2 -- 3
        # Couper 1-2 isole {1} (val 10) et {2,3} (val 50) -> min(10,50) = 10
        # Couper 2-3 isole {1,2} (val 30) et {3} (val 30) -> min(30,30) = 30
        edges_tree = DataFrame(source = [1, 2], target = [2, 3])

        # Cas B : Réseau en Boucle (Cycle) -> 1 -- 2 -- 3 -- 1
        # Couper n'importe quelle arête ne casse pas la connectivité du graphe.
        # Le score doit être égal à la valeur totale du réseau (60).
        edges_cycle = DataFrame(source = [1, 2, 3], target = [2, 3, 1])

        # ACT
        scored_tree = calculate_edge_scores!(copy(nodes), edges_tree)
        scored_cycle = calculate_edge_scores!(copy(nodes), edges_cycle)

        # ASSERT : Vérification des Mathématiques
        # 1. Le graphe en ligne (Les ponts)
        @test hasproperty(scored_tree, :score) # La colonne a-t-elle été créée ?
        @test scored_tree.score[1] == 10.0     # Score de l'arête 1-2
        @test scored_tree.score[2] == 30.0     # Score de l'arête 2-3

        # 2. Le graphe cyclique (La résilience parfaite)
        @test scored_cycle.score[1] == 60.0
        @test scored_cycle.score[2] == 60.0
        @test scored_cycle.score[3] == 60.0
    end

    @testset "Évaluation Parallèle par Batch (Remplacement des Inf)" begin
        # ARRANGE
        # On invente un batch de 3 vecteurs d'investissement X
        batch = [
            [1, 1, 1], # Devrait renvoyer 500
            [0, 0, 0], # Devrait renvoyer Inf (capé à 1e12)
            [1, 0, 0]  # Devrait renvoyer 1000
        ]
        
        # On passe des DataFrames vides car notre mock `evaluate_single_configuration` s'en fout
        dummy_df = DataFrame() 
        dummy_scenarios = []

        # ACT
        results = evaluate_batch_parallel(batch, dummy_df, dummy_df, dummy_scenarios)

        # ASSERT
        @test length(results) == 3
        @test results[1] == 500.0
        @test results[2] == 1e12  # Le remplacement a-t-il bien fonctionné ?
        @test results[3] == 1000.0
    end
end