using Test
using DataFrames

include("../../src/core/types.jl")
include("../../src/solvers/unzipper.jl")


# 1. On "Mock" GridData pour intercepter le budget local et fournir les coûts
# =====================================================================
# LE MOCKING : L'Isolation de l'Unzipper
# =====================================================================

# 1. On "Mock" UNIQUEMENT la structure de Solution (car on ne veut pas lancer Gurobi)
struct MockSolution
    x_R_bat::Dict{Int, Float64}
    x_R_gen::Dict{Int, Float64}
end

# 2. Le Sabotage : On force Gurobi à faire un placement déterministe
# L'Unzipper va envoyer un VRAI GridData, on modifie donc la signature ici.
# (scenarios est intercepté comme un String "Mock Scenarios", c'est voulu).
function run_benders(data::GridData, scenarios; max_iter=30, tol=1e-3)
    return MockSolution(
        Dict(1 => 50.0), # On force 50kW Bat sur le Nœud Local 1
        Dict(2 => 20.0)  # On force 20kW Gen sur le Nœud Local 2
    )
end

# On intercepte la projection stochastique
project_scenarios(raw, zones, mask) = "Mock Scenarios"

project_scenarios(raw, zones, mask) = "Mock Scenarios"

# =====================================================================
# LE TEST UNITAIRE
# =====================================================================

@testset "Module SOLVERS : Tests du Smart Unzipper" begin

    @testset "Extraction et Traduction Inverse des Nœuds Physiques" begin
        # 1. ARRANGE : La topologie physique globale
        nodes_df = DataFrame(
            id = [1, 2, 3, 4],
            demand_kW = [10.0, 10.0, 50.0, 50.0],
            cost_Wi = [1.0, 1.0, 1.0, 1.0],
            is_root = [1, 0, 0, 0],
            is_bat_candidate = [1, 1, 1, 1],
            is_gen_candidate = [1, 1, 1, 1],
            is_pv_candidate = [0, 0, 0, 0],
            max_pv_kW = [0.0, 0.0, 0.0, 0.0]
        )

        edges_df = DataFrame(
            edge_id = [101, 102, 103],
            source = [1, 2, 3],
            target = [2, 3, 4],
            length_km = [1.0, 1.0, 1.0],
            capacity = [100.0, 100.0, 100.0]
        )

        # On simule la sortie de ton Réducteur (L'Étage 1)
        # Le SN 1 contient les nœuds physiques 1 et 2.
        # Le SN 2 contient les nœuds physiques 3 et 4.
        super_nodes = [
            SuperNode(1, [1, 2], true, 20.0, 2.0, true, true, false, 0.0),
            SuperNode(2, [3, 4], false, 100.0, 2.0, true, true, false, 0.0)
        ]

        # La macro-solution a décidé d'investir UNIQUEMENT sur le SN 2
        macro_solution = MockSolution(
            Dict(2 => 100.0), # 100 kW Bat sur Super-Nœud 2
            Dict{Int, Float64}() # 0 Gen
        )

        # 2. ACT
        investments = run_hierarchical_unzipping(macro_solution, super_nodes, nodes_df, edges_df, [])

        # 3. ASSERT : Le Verdict de l'Ingénierie
        
        # Le SN 1 doit avoir été ignoré. Le code n'a dû traiter que le SN 2.
        # Notre mock Gurobi a généré 2 investissements locaux (1 Bat, 1 Gen).
        @test length(investments) == 2

        inv_bat = filter(x -> x["type"] == "Battery", investments)[1]
        inv_gen = filter(x -> x["type"] == "Generator", investments)[1]

        # Vérification critique de la traduction inverse (local_to_phys)
        # La Batterie a été posée sur le "Local 1" du SN 2. Le Local 1 correspond au Physique 3.
        @test inv_bat["node_id"] == 3 
        @test inv_bat["capacity_kW"] == 50.0

        # Le Générateur a été posé sur le "Local 2" du SN 2. Le Local 2 correspond au Physique 4.
        @test inv_gen["node_id"] == 4 
        @test inv_gen["capacity_kW"] == 20.0
    end
end