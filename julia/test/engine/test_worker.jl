@testset "Worker pipeline orchestration" begin
    mock_reducer   = (n, e, cfg) -> (SuperNode[], ReducedEdge[], Vector{Int}[], Int[])
    mock_projector = (raw, zones, mask) -> [(node_status = Float64[], edge_status = Float64[])]
    mock_solver    = (data, sc; max_iter = 30, tol = 1e-3) -> (UB = 42.42,)

    ub = evaluate_single_configuration(
        [1, 3], DataFrame(), DataFrame(), RawScenario[];
        reducer = mock_reducer,
        projector = mock_projector,
        solver = mock_solver
    )
    @test ub == 42.42
    @test ub isa Float64
end