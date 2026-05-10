# test/test_loader.jl
using Test
using JSON3

# On importe la source de vérité
include("../src/types.jl")
include("../src/loader.jl")

@testset "Module CORE : Tests du Loader JSON" begin
    @testset "Chargement d'un graphe réduit (Vérification des types et SOTA)" begin
        mktempdir() do temp_dir
            test_filepath = joinpath(temp_dir, "mock_grid.json")
            
            # 1. ARRANGE : On simule un JSON strict, purgé des probabilités de pannes
            mock_json = """
            {
                "budget_R": 5000000.0,
                "budget_PV": 100000.0,
                "nodes": [
                    {
                        "id": 1,
                        "original_nodes": [1, 2],
                        "is_root": true,
                        "demand_kW": 150.5,
                        "cost_Wi": 1.0,
                        "has_bat_candidate": true,
                        "has_gen_candidate": false,
                        "has_pv_candidate": false,
                        "max_pv_kW": 0.0
                    }
                ],
                "edges": [
                    {
                        "edge_id": 105,
                        "src": 1,
                        "dst": 2,
                        "length_km": 5.0,
                        "capacity": 1000.0,
                        "has_switch_candidate": true
                    }
                ]
            }
            """
            write(test_filepath, mock_json)
            
            # 2. ACT
            data = load_reduced_graph(test_filepath)
            
            # 3. ASSERT
            # Vérification de l'intégration avec types.jl
            @test length(data.nodes) == 1
            @test length(data.edges) == 1
            
            # Vérification des IDs critiques pour l'Unzipper
            @test data.nodes[1].original_nodes == [1, 2]
            @test data.edges[1].edge_id == 105
            
            # Vérification des VRAIES valeurs SOTA (La correction du bug)
            @test data.cost_bat_kWh == 185.0
            @test data.cost_gen_kW == 2240.0
        end
    end
end