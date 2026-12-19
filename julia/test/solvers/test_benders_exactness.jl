using JuMP
using HiGHS

"""
Exact monolithic Extensive Form (EF) MILP for E-CD-LP (Eq. 31 in Rossmann et al., 2026).
Used as mathematical ground truth to verify Benders decomposition exactness.
"""
function solve_extensive_form(data::GridData, scenarios)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    set_optimizer_attribute(model, "mip_rel_gap", 1e-6)

    N = length(data.nodes)
    E = length(data.edges)
    K = length(scenarios)

    bat_c = [i for i in 1:N if data.nodes[i].has_bat_candidate]
    gen_c = [i for i in 1:N if data.nodes[i].has_gen_candidate]
    pv_c  = [i for i in 1:N if data.nodes[i].has_pv_candidate]
    sw_c  = [e for e in 1:E if data.edges[e].has_switch_candidate]

    bat_set = Set(bat_c)
    gen_set = Set(gen_c)
    pv_set  = Set(pv_c)
    sw_set  = Set(sw_c)

    # First-stage investment variables
    @variable(model, x_bat_kW[bat_c]  >= 0.0)
    @variable(model, x_bat_kWh[bat_c] >= 0.0)
    @variable(model, x_gen_kW[gen_c]  >= 0.0)
    @variable(model, x_pv_kW[pv_c]    >= 0.0)
    @variable(model, x_H[1:E], Bin)
    @variable(model, x_SW_src[sw_c], Bin)
    @variable(model, x_SW_dst[sw_c], Bin)

    invest_R = sum(data.cost_bat_kW * x_bat_kW[i] + data.cost_bat_kWh * x_bat_kWh[i] for i in bat_c; init = 0.0) +
               sum(data.cost_gen_kW * x_gen_kW[i] for i in gen_c; init = 0.0) +
               sum(data.cost_switch * (x_SW_src[e] + x_SW_dst[e]) for e in sw_c; init = 0.0) +
               sum(data.cost_harden_km * data.edges[e].length_km * x_H[e] for e in 1:E; init = 0.0)

    @constraint(model, sum(x_pv_kW[i] for i in pv_c; init = 0.0) <= data.budget_PV)
    @constraint(model, [i = pv_c], x_pv_kW[i] <= data.nodes[i].max_pv_kW)
    @constraint(model, invest_R <= data.budget_R)

    # Second-stage continuous recourse variables across all K scenarios
    total_demand = sum(n.demand_kW for n in data.nodes; init = 0.0)
    M_CAP = max(1e4, 2.0 * total_demand)
    M_SUB = max(1e6, 10.0 * total_demand)

    @variable(model, 0.0 <= y[1:N, 1:K] <= 1.0)
    @variable(model, 0.0 <= z_src[1:E, 1:K] <= 1.0)
    @variable(model, 0.0 <= z_dst[1:E, 1:K] <= 1.0)
    @variable(model, 0.0 <= w[1:E, 1:K] <= 1.0)
    @variable(model, f[1:E, 1:K])
    @variable(model, 0.0 <= v[1:N, 1:K] <= 1.0)
    @variable(model, g_sub[1:N, 1:K] >= 0.0)
    @variable(model, g_bat[1:N, 1:K] >= 0.0)
    @variable(model, g_gen[1:N, 1:K] >= 0.0)
    @variable(model, g_pv[1:N, 1:K]  >= 0.0)

    for (k, sc) in enumerate(scenarios)
        for e in 1:E
            sw_s = e in sw_set ? x_SW_src[e] : 0.0
            sw_d = e in sw_set ? x_SW_dst[e] : 0.0
            @constraint(model, -z_src[e, k] <= sw_s - 1.0)
            @constraint(model, -z_dst[e, k] <= sw_d - 1.0)

            line_avail = sc.edge_status[e] + (1.0 - sc.edge_status[e]) * x_H[e]
            src = data.edges[e].source
            dst = data.edges[e].target

            @constraint(model, w[e, k] <= line_avail)
            @constraint(model, y[src, k] + z_src[e, k] <= 1.0 + line_avail)
            @constraint(model, y[dst, k] + z_dst[e, k] <= 1.0 + line_avail)

            @constraint(model, w[e, k] <= z_src[e, k])
            @constraint(model, w[e, k] <= z_dst[e, k])
            @constraint(model, w[e, k] <= y[src, k])
            @constraint(model, w[e, k] <= y[dst, k])
            @constraint(model, -y[src, k] + z_src[e, k] + z_dst[e, k] + y[dst, k] <= 2.0)
            @constraint(model,  y[src, k] + z_src[e, k] + z_dst[e, k] - y[dst, k] <= 2.0)

            @constraint(model, f[e, k] <=  data.edges[e].capacity * w[e, k])
            @constraint(model, f[e, k] >= -data.edges[e].capacity * w[e, k])
        end

        for i in 1:N
            @constraint(model, v[i, k] <= y[i, k] * sc.node_status[i])
            @constraint(model, g_sub[i, k] <= M_SUB * (data.nodes[i].is_root ? 1.0 : 0.0) * y[i, k] * sc.node_status[i])
            @constraint(model, g_bat[i, k] <= (i in bat_set ? x_bat_kW[i]  : 0.0))
            @constraint(model, g_bat[i, k] <= (i in bat_set ? x_bat_kWh[i] : 0.0))
            @constraint(model, g_gen[i, k] <= (i in gen_set ? x_gen_kW[i]  : 0.0))
            @constraint(model, g_pv[i, k]  <= (i in pv_set  ? x_pv_kW[i]   : 0.0))

            @constraint(model, g_bat[i, k] <= M_CAP * y[i, k] * sc.node_status[i])
            @constraint(model, g_gen[i, k] <= M_CAP * y[i, k] * sc.node_status[i])
            @constraint(model, g_pv[i, k]  <= M_CAP * y[i, k] * sc.node_status[i])

            @constraint(model,
                sum(f[e, k] for e in in_edges(i, data);  init = 0.0) -
                sum(f[e, k] for e in out_edges(i, data); init = 0.0) +
                g_sub[i, k] + g_bat[i, k] + g_gen[i, k] + g_pv[i, k] >= data.nodes[i].demand_kW * v[i, k]
            )
        end
    end

    @objective(model, Min,
        (1.0 / K) * sum(
            data.nodes[i].demand_kW * data.nodes[i].cost_Wi * (1.0 - v[i, k])
            for k in 1:K, i in 1:N
        )
    )

    optimize!(model)
    @assert termination_status(model) == MOI.OPTIMAL "EF status: $(termination_status(model))"
    return objective_value(model)
end

function _load_direct_grid(data_dir::String)
    nodes_df = load_nodes(joinpath(data_dir, "nodes.csv"))
    edges_df = load_edges(joinpath(data_dir, "edges.csv"))
    raw_sc   = load_raw_scenarios(joinpath(data_dir, "scenarios.json"))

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

    return GridData(nodes, edges), raw_sc
end

@testset "Benders exactness vs Monolithic Extensive Form (EF)" begin
    @testset "Multi-technology stress test (Bat + Gen + PV + Dual Switches + Hardening)" begin
        # 5-node tree: 1(sub) -- 2 -- 3, 2 -- 4 -- 5
        # Tight budget forcing joint use of switches, hardening, battery, gen, and PV
        nodes = [
            SuperNode(1, [1], true,  0.0,   0.0, false, false, false, 0.0),
            SuperNode(2, [2], false, 80.0,  2.0, true,  false, true,  40.0),
            SuperNode(3, [3], false, 120.0, 5.0, false, true,  true,  30.0),
            SuperNode(4, [4], false, 60.0,  1.5, true,  true,  false, 0.0),
            SuperNode(5, [5], false, 150.0, 4.0, false, false, true,  50.0)
        ]
        edges = [
            ReducedEdge(1, 2, 1, 0.15, 500.0, true),
            ReducedEdge(2, 3, 2, 0.20, 500.0, true),
            ReducedEdge(2, 4, 3, 0.10, 500.0, true),
            ReducedEdge(4, 5, 4, 0.12, 500.0, true)
        ]
        grid = GridData(nodes, edges; budget_R = 260_000.0, budget_PV = 60.0)
        scenarios = [
            RawScenario([1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], [0.0, 80.0, 120.0, 60.0, 150.0]),
            RawScenario([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 80.0, 120.0, 60.0, 150.0]),
            RawScenario([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.0, 80.0, 120.0, 60.0, 150.0]),
            RawScenario([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0], [0.0, 80.0, 120.0, 60.0, 150.0]),
            RawScenario([0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 80.0, 120.0, 60.0, 150.0]),
            RawScenario([1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.0, 80.0, 120.0, 60.0, 150.0])
        ]

        ef_opt = solve_extensive_form(grid, scenarios)
        b_sol  = run_benders(grid, scenarios; max_iter = 150, tol = 1e-4)

        @info "Multi-tech stress test" EF_opt = round(ef_opt, digits=6) Benders_UB = round(b_sol.UB, digits=6) Benders_LB = round(b_sol.LB, digits=6) iters = b_sol.iterations
        @test b_sol.converged
        @test isapprox(b_sol.UB, ef_opt; atol = 1e-2, rtol = 1e-3)
        @test isapprox(b_sol.LB, ef_opt; atol = 1e-2, rtol = 1e-3)
    end

    @testset "5N-20S dataset exact match" begin
        data_dir = joinpath(@__DIR__, "..", "..", "data", "raw", "5N-20S")
        grid, raw_sc = _load_direct_grid(data_dir)
        ef_opt = solve_extensive_form(grid, raw_sc)
        b_sol  = run_benders(grid, raw_sc; max_iter = 100, tol = 1e-4)

        @info "5N-20S exactness" EF_opt = round(ef_opt, digits=6) Benders_UB = round(b_sol.UB, digits=6) iters = b_sol.iterations
        @test b_sol.converged
        @test isapprox(b_sol.UB, ef_opt; atol = 1e-3, rtol = 1e-4)
    end

    # Optional local verification on 8N-20S and 13N-20S when present on disk
    for inst in ("8N-20S", "13N-20S")
        data_dir = joinpath(@__DIR__, "..", "..", "data", "raw", inst)
        if isdir(data_dir)
            @testset "$inst local exact match" begin
                grid, raw_sc = _load_direct_grid(data_dir)
                ef_opt = solve_extensive_form(grid, raw_sc)
                b_sol  = run_benders(grid, raw_sc; max_iter = 150, tol = 1e-4)

                @info "$inst exactness" EF_opt = round(ef_opt, digits=6) Benders_UB = round(b_sol.UB, digits=6) Benders_LB = round(b_sol.LB, digits=6) iters = b_sol.iterations
                @test b_sol.converged
                @test isapprox(b_sol.UB, ef_opt; atol = 1e-2, rtol = 1e-3)
            end
        end
    end
end