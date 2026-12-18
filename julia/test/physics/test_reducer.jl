@testset "Topological contraction & criticality conservation" begin
    nodes_df = DataFrame(
        node_id = [1, 2, 3, 4],
        demand_kW = [10.0, 20.0, 100.0, 200.0],
        cost_Wi = [1.0, 4.0, 5.0, 2.0],
        is_root = [1, 0, 0, 0],
        has_bat_candidate = [0, 1, 0, 0],
        has_gen_candidate = [0, 0, 1, 0],
        has_pv_candidate = [0, 0, 0, 1],
        max_pv_kW = [0.0, 0.0, 0.0, 50.0]
    )

    edges_df = DataFrame(
        edge_id = [101, 102, 103],
        source = [1, 2, 3],
        target = [2, 3, 4],
        length_km = [5.0, 10.0, 5.0],
        capacity = [1000.0, 1000.0, 1000.0],
        has_switch_candidate = [1, 1, 1]
    )

    super_nodes, reduced_edges, zones, mask = reduce_topology(nodes_df, edges_df, [102])

    @test length(super_nodes) == 2
    @test length(reduced_edges) == 1
    @test mask == [2]
    @test reduced_edges[1].original_edge_id == 102

    # Exact conservation of total weighted demand: sum(d_i * W_i)
    orig_weighted = sum(nodes_df.demand_kW .* nodes_df.cost_Wi)
    red_weighted  = sum(sn.demand_kW * sn.cost_Wi for sn in super_nodes)
    @test isapprox(orig_weighted, red_weighted; atol = 1e-9)

    sn_root   = super_nodes[findfirst(sn -> sn.is_root, super_nodes)]
    sn_island = super_nodes[findfirst(sn -> !sn.is_root, super_nodes)]

    @test sn_root.demand_kW == 30.0
    @test isapprox(sn_root.cost_Wi, (10.0 * 1.0 + 20.0 * 4.0) / 30.0; atol = 1e-9)
    @test sn_root.has_bat_candidate == true
    @test sn_root.has_gen_candidate == false

    @test sn_island.demand_kW == 300.0
    @test isapprox(sn_island.cost_Wi, (100.0 * 5.0 + 200.0 * 2.0) / 300.0; atol = 1e-9)
    @test sn_island.has_gen_candidate == true
    @test sn_island.has_pv_candidate == true
    @test sn_island.max_pv_kW == 50.0
end