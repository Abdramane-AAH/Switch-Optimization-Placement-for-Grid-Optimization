using Test
using JSON3

include("../../src/core/types.jl")
include("../../src/core/io.jl")

# On suppose que le type RawScenario est chargé via le Chef d'Orchestre (runtests.jl)
# Mais au cas où, on vérifie que la logique d'I/O est inviolable.

@testset "Module CORE : Tests d'Entrée/Sortie (I/O)" begin

    @testset "Lecture des Scénarios (load_raw_scenarios)" begin
        mktempdir() do temp_dir
            test_filepath = joinpath(temp_dir, "abder_scenarios_mock.json")
            
            # 1. ARRANGE : On simule la sortie Python d'Abder (Un tableau JSON)
            mock_json_string = """
            [
                {
                    "node_failures": [1.0, 0.0],
                    "edge_failures": [1.0],
                    "node_demands_kW": [500.0, 0.0]
                },
                {
                    "node_failures": [1.0, 1.0],
                    "edge_failures": [0.0],
                    "node_demands_kW": [550.0, 10.0]
                }
            ]
            """
            write(test_filepath, mock_json_string)

            # 2. ACT : Ta fonction
            scenarios = load_raw_scenarios(test_filepath)

            # 3. ASSERT : Vérification des allocations
            @test length(scenarios) == 2 # Doit avoir lu 2 scénarios
            
            # Vérification du typage strict (le Vector{Float64} que tu as forcé)
            @test typeof(scenarios[1].node_failures) == Vector{Float64}
            
            # Vérification de l'intégrité de la donnée
            @test scenarios[1].node_failures == [1.0, 0.0]
            @test scenarios[2].node_demands_kW == [550.0, 10.0]
        end
    end

    @testset "Écriture de la Solution (export_macro_solution)" begin
        mktempdir() do temp_dir
            # On demande d'écrire dans un sous-dossier qui n'existe pas encore
            # pour tester ton mkpath(dir)
            test_filepath = joinpath(temp_dir, "outputs", "final_solution.json")
            
            # 1. ARRANGE : Duck Typing. On utilise des NamedTuples pour imiter tes structs
            mock_solution = (
                UB = 1.2e6, 
                x_R_bat = [100.0, 50.0], 
                x_R_gen = [0.0, 0.0], 
                x_H = [1.0, 0.0], 
                x_SW = [1.0, 1.0]
            )
            mock_super_nodes = [
                (id = 1, original_nodes = [1, 2, 3]),
                (id = 2, original_nodes = [4, 5])
            ]
            mock_config = [1, 0, 1]

            # 2. ACT
            export_macro_solution(mock_solution, mock_super_nodes, mock_config, test_filepath)

            # 3. ASSERT
            # Le dossier "outputs" et le fichier ont-ils été créés ?
            @test isfile(test_filepath)
            
            # On relit le fichier généré pour vérifier la structure
            written_data = JSON3.read(read(test_filepath))
            
            @test written_data["expected_load_shed"] == 1.2e6
            @test written_data["switch_configuration"] == [1, 0, 1]
            @test written_data["investments"]["batteries_kW"] == [100.0, 50.0]
            
            # Vérification de la logique de mapping des Super-Nœuds
            # JSON3 convertit les clés entières de ton Dict en chaînes de caractères (Strings)
            @test written_data["super_nodes_mapping"]["1"] == [1, 2, 3]
        end
    end
end