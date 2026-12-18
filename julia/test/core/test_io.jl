@testset "Scenario ingestion (canonical & legacy keys)" begin
    mktempdir() do temp_dir
        canonical_path = joinpath(temp_dir, "scenarios_canonical.json")
        write(canonical_path, """
        [
            {"node_status": [1.0, 0.0], "edge_status": [1.0], "node_demands_kW": [500.0, 0.0]},
            {"node_status": [1.0, 1.0], "edge_status": [0.0], "node_demands_kW": [550.0, 10.0]}
        ]
        """)
        sc = load_raw_scenarios(canonical_path)
        @test length(sc) == 2
        @test sc[1] isa RawScenario
        @test sc[1].node_status == [1.0, 0.0]
        @test sc[2].edge_status == [0.0]
        @test sc[2].node_demands_kW == [550.0, 10.0]

        legacy_path = joinpath(temp_dir, "scenarios_legacy.json")
        write(legacy_path, """
        [
            {"node_failures": [1.0, 0.0], "edge_failures": [0.0], "node_demands_kW": [100.0, 200.0]}
        ]
        """)
        sc_legacy = load_raw_scenarios(legacy_path)
        @test length(sc_legacy) == 1
        @test sc_legacy[1].node_status == [1.0, 0.0]
        @test sc_legacy[1].edge_status == [0.0]
    end
end

@testset "Macro & physical plan export" begin
    mktempdir() do temp_dir
        macro_path = joinpath(temp_dir, "nested", "macro_solution.json")
        mock_solution = (
            LB = 950.0,
            UB = 1000.0,
            x_R_bat = Dict(1 => 100.0, 2 => 50.0),
            x_R_batE = Dict(1 => 200.0, 2 => 100.0),
            x_R_gen = Dict(1 => 0.0, 2 => 0.0),
            x_H = [1.0, 0.0],
            x_SW_src = Dict(1 => 1.0),
            x_SW_dst = Dict(1 => 0.0)
        )
        mock_super_nodes = [
            (id = 1, original_nodes = [1, 2, 3]),
            (id = 2, original_nodes = [4, 5])
        ]
        export_macro_solution(mock_solution, mock_super_nodes, [101], macro_path)

        @test isfile(macro_path)
        written = JSON3.read(read(macro_path, String))
        @test written["expected_load_shed"] == 1000.0
        @test written["lower_bound"] == 950.0
        @test written["switch_configuration"] == [101]
        @test written["investments"]["switches_src"]["1"] == 1.0
        @test written["super_nodes_mapping"]["1"] == [1, 2, 3]
    end
end