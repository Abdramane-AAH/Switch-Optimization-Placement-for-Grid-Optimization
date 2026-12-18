@testset "Common Random Numbers scenario projection" begin
    raw_scenarios = [
        RawScenario([1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [10.0, 30.0, 100.0, 100.0]),
        RawScenario([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [10.0, 30.0, 100.0, 100.0])
    ]
    zones = [[1, 2], [3, 4]]
    valid_edges_mask = [2]

    proj = project_scenarios(raw_scenarios, zones, valid_edges_mask)
    @test length(proj) == 2

    # Scenario 1: zone 1 loses node 2 (30/40 kW -> 25% surviving); zone 2 fully survives (1.0)
    @test isapprox(proj[1].node_status[1], 0.25; atol = 1e-9)
    @test isapprox(proj[1].node_status[2], 1.0;  atol = 1e-9)
    @test proj[1].edge_status == [0.0]

    # Scenario 2: zone 1 fully survives (1.0); zone 2 completely outaged (0.0)
    @test isapprox(proj[2].node_status[1], 1.0; atol = 1e-9)
    @test isapprox(proj[2].node_status[2], 0.0; atol = 1e-9)
    @test proj[2].edge_status == [1.0]

    # Single-node zones with no internal edges (unzipper case)
    proj_local = project_scenarios(raw_scenarios, [[3], [4]], Int[])
    @test proj_local[1].node_status == [1.0, 1.0]
    @test isempty(proj_local[1].edge_status)
end