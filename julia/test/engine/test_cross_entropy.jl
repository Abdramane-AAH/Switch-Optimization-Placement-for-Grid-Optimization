@testset "Edge bridge criticality scoring" begin
    nodes = DataFrame(
        node_id = [1, 2, 3],
        demand_kW = [10.0, 20.0, 30.0],
        cost_Wi = [1.0, 1.0, 1.0]
    )

    edges_tree = DataFrame(edge_id = [1, 2], source = [1, 2], target = [2, 3])
    scored_tree = calculate_edge_scores!(nodes, copy(edges_tree))
    @test scored_tree.score == [10.0, 30.0]

    edges_cycle = DataFrame(edge_id = [1, 2, 3], source = [1, 2, 3], target = [2, 3, 1])
    scored_cycle = calculate_edge_scores!(nodes, copy(edges_cycle))
    @test scored_cycle.score == [60.0, 60.0, 60.0]
end

@testset "Batch evaluation & non-finite penalty capping" begin
    mock_eval = (cfg, n, e, sc) -> isempty(cfg) ? Inf : (length(cfg) == 2 ? 500.0 : 1000.0)
    results = evaluate_batch_parallel(
        [[1, 2], Int[], [1]], DataFrame(), DataFrame(), RawScenario[];
        evaluator = mock_eval
    )
    @test results == [500.0, 1e12, 1000.0]
end

@testset "Cross-Entropy convergence with deterministic seed" begin
    nodes_df = DataFrame(
        node_id = [1, 2, 3],
        demand_kW = [0.0, 50.0, 100.0],
        cost_Wi = [0.0, 1.0, 2.0],
        is_root = [1, 0, 0],
        has_bat_candidate = [0, 1, 1],
        has_gen_candidate = [0, 1, 1],
        has_pv_candidate = [0, 0, 0],
        max_pv_kW = [0.0, 0.0, 0.0]
    )
    edges_df = DataFrame(
        edge_id = [1, 2],
        source = [1, 2],
        target = [2, 3],
        length_km = [1.0, 1.0],
        capacity = [500.0, 500.0],
        has_switch_candidate = [1, 1]
    )
    raw_sc = [RawScenario([1.0, 1.0, 1.0], [1.0, 0.0], [0.0, 50.0, 100.0])]

    # Prefer placing switch on edge 2
    mock_eval = (cfg, n, e, sc) -> (2 in cfg ? 10.0 : 100.0) + (1 in cfg ? 5.0 : 0.0)
    mock_solver = (data, sc; max_iter = 50, tol = 1e-4) -> (
        LB = 10.0, UB = 10.0, x_R_bat = Dict{Int, Float64}(), x_R_gen = Dict{Int, Float64}()
    )

    best_cfg, macro_sol, super_nodes = run_cross_entropy(
        nodes_df, edges_df, raw_sc;
        k = 8, G = 4, seed = 42,
        evaluator = mock_eval,
        solver = mock_solver,
        verbose = false
    )
    @test best_cfg == [2]
    @test macro_sol.UB == 10.0
    @test length(super_nodes) == 2
end