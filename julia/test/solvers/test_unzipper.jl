@testset "Hierarchical unzipper local mapping & budget conservation" begin
    nodes_df = DataFrame(
        node_id = [1, 2, 3, 4],
        demand_kW = [10.0, 10.0, 50.0, 50.0],
        cost_Wi = [1.0, 1.0, 1.0, 1.0],
        is_root = [1, 0, 0, 0],
        has_bat_candidate = [1, 1, 1, 1],
        has_gen_candidate = [1, 1, 1, 1],
        has_pv_candidate = [0, 0, 0, 0],
        max_pv_kW = [0.0, 0.0, 0.0, 0.0]
    )
    edges_df = DataFrame(
        edge_id = [101, 102, 103],
        source = [1, 2, 3],
        target = [2, 3, 4],
        length_km = [1.0, 1.0, 1.0],
        capacity = [100.0, 100.0, 100.0],
        has_switch_candidate = [1, 1, 1]
    )

    super_nodes = [
        SuperNode(1, [1, 2], true,  20.0, 1.0, true, true, false, 0.0),
        SuperNode(2, [3, 4], false, 100.0, 1.0, true, true, false, 0.0)
    ]
    macro_solution = (
        x_R_bat  = Dict(2 => 100.0),
        x_R_batE = Dict(2 => 200.0),
        x_R_gen  = Dict{Int, Float64}()
    )

    captured = Ref{Any}(nothing)
    mock_solver = (data, sc; max_iter = 30, tol = 1e-3) -> begin
        captured[] = data
        return (
            x_R_bat  = Dict(1 => 50.0),
            x_R_batE = Dict(1 => 100.0),
            x_R_gen  = Dict(2 => 20.0)
        )
    end
    mock_projector = (raw, zones, mask) -> [(node_status = [1.0, 1.0], edge_status = [1.0])]

    investments = run_hierarchical_unzipping(
        macro_solution, super_nodes, nodes_df, edges_df, RawScenario[];
        solver = mock_solver, projector = mock_projector
    )

    # Verify local subgraph structure passed to the solver (source/target order bug fixed!)
    local_data = captured[]
    @test length(local_data.nodes) == 2
    @test length(local_data.edges) == 1
    @test local_data.edges[1].source == 1
    @test local_data.edges[1].target == 2
    @test local_data.edges[1].original_edge_id == 103
    @test isapprox(local_data.budget_R, 100.0 * 371.0 + 200.0 * 185.0; atol = 1e-6)

    # Verify inverse physical ID translation: Local 1 -> Phys 3, Local 2 -> Phys 4
    @test length(investments) == 2
    inv_bat = only(filter(x -> x["type"] == "Battery", investments))
    inv_gen = only(filter(x -> x["type"] == "Generator", investments))
    @test inv_bat["node_id"] == 3
    @test inv_bat["capacity_kW"] == 50.0
    @test inv_bat["energy_kWh"] == 100.0
    @test inv_gen["node_id"] == 4
    @test inv_gen["capacity_kW"] == 20.0
end