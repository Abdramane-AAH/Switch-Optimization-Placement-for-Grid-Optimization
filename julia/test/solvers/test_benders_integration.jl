@testset "End-to-end HiGHS Benders convergence on 5N-20S instance" begin
    data_dir = joinpath(@__DIR__, "..", "..", "data", "raw", "5N-20S")
    nodes_df = load_nodes(joinpath(data_dir, "nodes.csv"))
    edges_df = load_edges(joinpath(data_dir, "edges.csv"))
    raw_scenarios = load_raw_scenarios(joinpath(data_dir, "scenarios.json"))

    nodes = [SuperNode(
        Int(row.node_id), [Int(row.node_id)], row.is_root == 1,
        Float64(row.demand_kW), Float64(row.cost_Wi),
        row.has_bat_candidate == 1, row.has_gen_candidate == 1,
        row.has_pv_candidate == 1, Float64(row.max_pv_kW)
    ) for row in eachrow(nodes_df)]

    edges = [ReducedEdge(
        Int(row.source), Int(row.target), Int(row.edge_id),
        Float64(row.length_km), Float64(row.capacity),
        row.has_switch_candidate == 1
    ) for row in eachrow(edges_df)]

    grid = GridData(nodes, edges)
    sol = run_benders(grid, raw_scenarios; max_iter = 50, tol = 1e-4)

    @test sol.converged
    @test isfinite(sol.UB)
    @test sol.LB <= sol.UB + 1e-4
    @test sol.UB >= -1e-6

    # Verify total spend respects resilience budget
    spend = sum(grid.cost_bat_kW * sol.x_R_bat[i] + grid.cost_bat_kWh * sol.x_R_batE[i] for i in keys(sol.x_R_bat); init = 0.0) +
            sum(grid.cost_gen_kW * sol.x_R_gen[i] for i in keys(sol.x_R_gen); init = 0.0) +
            sum(grid.cost_switch * (sol.x_SW_src[e] + sol.x_SW_dst[e]) for e in keys(sol.x_SW_src); init = 0.0) +
            sum(grid.cost_harden_km * grid.edges[e].length_km * sol.x_H[e] for e in 1:length(grid.edges); init = 0.0)
    @test spend <= grid.budget_R + 1e-3
end

@testset "Full Reduce -> Benders -> Unzip pipeline with HiGHS" begin
    data_dir = joinpath(@__DIR__, "..", "..", "data", "raw", "5N-20S")
    nodes_df = load_nodes(joinpath(data_dir, "nodes.csv"))
    edges_df = load_edges(joinpath(data_dir, "edges.csv"))
    raw_scenarios = load_raw_scenarios(joinpath(data_dir, "scenarios.json"))

    super_nodes, reduced_edges, zones, mask = reduce_topology(nodes_df, edges_df, [1, 3])
    @test length(super_nodes) == 3
    @test length(reduced_edges) == 2

    reduced_scenarios = project_scenarios(raw_scenarios, zones, mask)
    macro_data = GridData(super_nodes, reduced_edges; budget_R = 400_000.0)
    macro_sol = run_benders(macro_data, reduced_scenarios; max_iter = 40, tol = 1e-3)

    @test macro_sol.converged
    @test isfinite(macro_sol.UB)

    physical_plan = run_hierarchical_unzipping(macro_sol, super_nodes, nodes_df, edges_df, raw_scenarios)
    @test physical_plan isa Vector{Dict{String, Any}}
    for inv in physical_plan
        @test inv["node_id"] in nodes_df.node_id
        @test inv["capacity_kW"] > 0.0
    end
end