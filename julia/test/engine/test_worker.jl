using Test
using DataFrames

# 1. On importe ton fichier source (qui contient evaluate_single_configuration)
include("../../src/engine/worker.jl")

# =====================================================================
# LE MOCKING : On écrase temporairement les fonctions complexes pour
# isoler evaluate_single_configuration de Gurobi et des calculs lourds.
# =====================================================================

# Fausse structure pour imiter le retour de run_benders
struct MockSolution
    UB::Float64
end

# On redéfinit les 4 fonctions appelées par ton worker pour qu'elles 
# ne fassent aucun calcul, mais qu'elles retournent des types valides.
reduce_topology(nodes, edges, config) = ("Faux_SuperNodes", "Fausses_Aretes", "Fausses_Zones", "Faux_Masque")

# Fausse structure GridData (Duck Typing)
struct MockGridData
    sn
    re
end
GridData(sn, re) = MockGridData(sn, re)

project_scenarios(raw, zones, mask) = "Faux_Scenarios_Projetes"

# LE VERROU : On empêche Gurobi de se lancer et on force la réponse à 42.42
run_benders(data, scenarios; max_iter=30, tol=1e-3) = MockSolution(42.42)

# =====================================================================
# LE TEST UNITAIRE
# =====================================================================

@testset "Module ENGINE : Tests du Worker" begin

    @testset "Orchestration du Pipeline evaluate_single_configuration" begin
        # 1. ARRANGE : On passe des variables totalement vides (car nos Mocks 
        # s'en moquent, ils renvoient des valeurs codées en dur).
        dummy_config = [1, 0, 1]
        dummy_nodes = DataFrame()
        dummy_edges = DataFrame()
        dummy_scenarios = []

        # 2. ACT : On lance ton "Chef d'orchestre"
        # Il va appeler nos fausses fonctions une par une sans s'en rendre compte.
        result_UB = evaluate_single_configuration(dummy_config, dummy_nodes, dummy_edges, dummy_scenarios)

        # 3. ASSERT : Vérification de la transmission du signal
        # Si le résultat vaut exactement 42.42, cela prouve de manière irréfutable
        # que le pipeline s'est exécuté sans erreur de typage ou de syntaxe,
        # de la première à la dernière ligne.
        @test result_UB == 42.42
        @test typeof(result_UB) == Float64
    end

end