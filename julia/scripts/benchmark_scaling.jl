using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Distributed
if nworkers() == 1
    addprocs(4; exeflags = "--project=$(joinpath(@__DIR__, ".."))")
end

@everywhere using GridOptimization

using CSV
using DataFrames
using JSON3
using Random

"""
Generate a realistic radial distribution feeder with a main backbone and
branching laterals, following outage and cost conventions from
Rossmann, Luedtke & Roald (2026), Section 4.1 & Table 7.
"""
function generate_radial_feeder(N::Int, K::Int; seed::Int = 42)
    rng = MersenneTwister(seed + N)

    # Build radial tree: main backbone + lateral branches (max degree <= 4)
    backbone_len = max(3, min(N, round(Int, 1.8 * sqrt(N))))
    sources = Int[]
    targets = Int[]
    deg = zeros(Int, N)

    for i in 2:backbone_len
        push!(sources, i - 1)
        push!(targets, i)
        deg[i - 1] += 1
        deg[i] += 1
    end

    for i in (backbone_len + 1):N
        # Prefer attaching to low-degree existing nodes to mimic distribution laterals
        cands = [u for u in 2:(i - 1) if deg[u] < 3]
        parent = isempty(cands) ? rand(rng, 2:(i - 1)) : rand(rng, cands)
        push!(sources, parent)
        push!(targets, i)
        deg[parent] += 1
        deg[i] += 1
    end

    # Node attributes: bus 1 is substation, realistic mix of critical & standard loads
    is_root = [i == 1 ? 1 : 0 for i in 1:N]
    demand_kW = Float64[
        i == 1 ? 0.0 : (rand(rng) < 0.15 ? 0.0 : round(20.0 + 140.0 * rand(rng), digits = 1))
        for i in 1:N
    ]
    cost_Wi = Float64[
        demand_kW[i] == 0.0 ? 0.0 : (rand(rng) < 0.20 ? 5.0 : (rand(rng) < 0.40 ? 2.0 : 1.0))
        for i in 1:N
    ]
    has_bat = [i == 1 ? 0 : (rand(rng) < 0.55 ? 1 : 0) for i in 1:N]
    has_gen = [i == 1 ? 0 : (rand(rng) < 0.45 ? 1 : 0) for i in 1:N]
    has_pv  = [i == 1 ? 0 : (rand(rng) < 0.30 ? 1 : 0) for i in 1:N]
    max_pv  = Float64[has_pv[i] == 1 ? round(20.0 + 80.0 * rand(rng), digits = 1) : 0.0 for i in 1:N]

    nodes_df = DataFrame(
        node_id = collect(1:N),
        demand_kW = demand_kW,
        cost_Wi = cost_Wi,
        has_bat_candidate = has_bat,
        has_gen_candidate = has_gen,
        has_pv_candidate = has_pv,
        max_pv_kW = max_pv,
        is_root = is_root
    )

    E = length(sources)
    total_demand = sum(demand_kW)
    edges_df = DataFrame(
        edge_id = collect(1:E),
        source = sources,
        target = targets,
        length_km = [round(0.15 + 0.45 * rand(rng), digits = 2) for _ in 1:E],
        capacity = fill(max(1000.0, 1.5 * total_demand), E),
        has_switch_candidate = ones(Int, E)
    )

    # Outage scenarios (Rossmann et al. 2026, Section 4.1):
    # p_line = 0.05 (reject zero-line-outage scenarios), p_sub = 0.50, p_node = 0.05
    scenarios = Vector{RawScenario}(undef, K)
    for k in 1:K
        e_status = ones(Float64, E)
        while all(==(1.0), e_status)
            for e in 1:E
                e_status[e] = rand(rng) < 0.05 ? 0.0 : 1.0
            end
        end
        n_status = ones(Float64, N)
        n_status[1] = rand(rng) < 0.50 ? 0.0 : 1.0
        for i in 2:N
            n_status[i] = rand(rng) < 0.05 ? 0.0 : 1.0
        end
        scenarios[k] = RawScenario(n_status, e_status, copy(demand_kW))
    end

    # Budget scaling: ~35% of full-battery cost (forces switch vs DER trade-offs)
    # PV budget: 25% of total demand (Rossmann et al., Section 4.1)
    budget_R  = max(300_000.0, round(0.35 * total_demand * 556.0; digits = -3))
    budget_PV = round(0.25 * total_demand; digits = 1)

    return nodes_df, edges_df, scenarios, budget_R, budget_PV
end

function run_pipeline_once(
    nodes_df, edges_df, scenarios, budget_R, budget_PV;
    max_cuts::Int, ce_k::Int = 8, ce_G::Int = 3, seed::Int = 42
)
    t0 = time()
    best_cfg, macro_sol, super_nodes = run_cross_entropy(
        nodes_df, edges_df, scenarios;
        k = ce_k, G = ce_G, max_cuts = max_cuts,
        budget_R = budget_R, budget_PV = budget_PV,
        eval_max_iter = 18, final_max_iter = 45,
        eval_time_limit = 6.0, seed = seed, verbose = false
    )
    _, reduced_edges, _, _ = reduce_topology(nodes_df, edges_df, best_cfg)
    phys_sol = reconstruct_physical_solution(
        macro_sol, super_nodes, reduced_edges, nodes_df, edges_df, scenarios;
        verbose = false
    )
    elapsed = time() - t0
    return (
        runtime_s = elapsed,
        n_super_nodes = length(super_nodes),
        best_cfg = best_cfg,
        super_nodes = super_nodes,
        reduced_edges = reduced_edges,
        macro_sol = macro_sol,
        phys_sol = phys_sol
    )
end

function main()
    results_dir = joinpath(@__DIR__, "..", "..", "results")
    mkpath(results_dir)

    println("==========================================================================")
    println("  GridOptimization Scaling Benchmark (13 -> 200 Nodes) | Workers: $(nworkers())")
    println("==========================================================================")

    # Warm-up JIT compilation on tiny 6-node instance so timings are pure solve times
    wn, we, ws, wbR, wbPV = generate_radial_feeder(6, 5; seed = 1)
    wgrid = build_direct_grid_data(wn, we; budget_R = wbR, budget_PV = wbPV)
    run_benders(wgrid, ws; max_iter = 5, tol = 1e-2)
    run_pipeline_once(wn, we, ws, wbR, wbPV; max_cuts = 3, ce_k = 4, ce_G = 1, seed = 1)

    # -------------------------------------------------------------------------
    # PART 1: Scaling from 13 to 200 Nodes (Direct Benders vs Reduce->CE->Unzip)
    # -------------------------------------------------------------------------
    K = 25
    direct_time_limit = 30.0
    sizes = [13, 34, 60, 100, 150, 200]
    cuts_map = Dict(13 => 9, 34 => 22, 60 => 26, 100 => 30, 150 => 34, 200 => 36)

    scaling_rows = NamedTuple[]
    snapshot_saved = false

    for N in sizes
        nodes_df, edges_df, scenarios, budget_R, budget_PV = generate_radial_feeder(N, K; seed = 42)
        direct_grid = build_direct_grid_data(nodes_df, edges_df; budget_R = budget_R, budget_PV = budget_PV)

        # Baseline (zero investments)
        base_shed = evaluate_physical_solution(direct_grid, scenarios, NamedTuple())

        # Direct Benders on full unreduced graph
        direct_sol = run_benders(
            direct_grid, scenarios;
            max_iter = 100, tol = 1e-3, time_limit = direct_time_limit, verbose = false
        )
        direct_shed = isfinite(direct_sol.UB) ? evaluate_physical_solution(direct_grid, scenarios, direct_sol) : NaN
        direct_gap_pct = (isfinite(direct_sol.UB) && direct_sol.UB > 1e-6) ?
                         round(100.0 * max(0.0, direct_sol.UB - direct_sol.LB) / direct_sol.UB; digits = 2) : NaN

        # Reduce -> Cross-Entropy -> Benders -> Unzip pipeline
        pipe = run_pipeline_once(
            nodes_df, edges_df, scenarios, budget_R, budget_PV;
            max_cuts = cuts_map[N], ce_k = 8, ce_G = 3, seed = 42
        )
        pipe_shed = evaluate_physical_solution(direct_grid, scenarios, pipe.phys_sol)

        compression_pct = round(100.0 * (1.0 - pipe.n_super_nodes / N); digits = 1)
        shed_avoided_pct = round(100.0 * (base_shed - pipe_shed) / max(1e-6, base_shed); digits = 1)
        direct_avoided_pct = isnan(direct_shed) ? NaN : round(100.0 * (base_shed - direct_shed) / max(1e-6, base_shed); digits = 1)
        gap_vs_direct_pct = isnan(direct_shed) ? NaN : round(100.0 * (pipe_shed - direct_shed) / max(1e-6, direct_shed); digits = 2)

        push!(scaling_rows, (
            nodes = N,
            edges = nrow(edges_df),
            scenarios = K,
            budget_R = budget_R,
            baseline_shed = round(base_shed; digits = 2),
            direct_time_s = round(direct_sol.runtime_s; digits = 2),
            direct_converged = direct_sol.converged,
            direct_iters = direct_sol.iterations,
            direct_mip_gap_pct = direct_gap_pct,
            direct_shed = isnan(direct_shed) ? NaN : round(direct_shed; digits = 2),
            direct_avoided_pct = direct_avoided_pct,
            super_nodes = pipe.n_super_nodes,
            compression_pct = compression_pct,
            pipeline_time_s = round(pipe.runtime_s; digits = 2),
            pipeline_shed = round(pipe_shed; digits = 2),
            pipeline_avoided_pct = shed_avoided_pct,
            gap_vs_direct_pct = gap_vs_direct_pct
        ))

        println("N=$(lpad(N, 3)) | Base=$(round(base_shed, digits=1)) | " *
                "Direct: $(round(direct_sol.runtime_s, digits=2))s (conv=$(direct_sol.converged), shed=$(isnan(direct_shed) ? "NaN" : round(direct_shed, digits=1))) | " *
                "Pipeline ($(pipe.n_super_nodes) SN, -$(compression_pct)%): $(round(pipe.runtime_s, digits=2))s (shed=$(round(pipe_shed, digits=1)), -$(shed_avoided_pct)% shed)")

        # Save detailed topological snapshot on N=60 for publication visualization
        if N == 60 && !snapshot_saved
            node_to_sn = Dict{Int, Int}()
            for sn in pipe.super_nodes
                for orig in sn.original_nodes
                    node_to_sn[orig] = sn.id
                end
            end
            snap = Dict(
                "nodes" => [Dict(
                    "id" => Int(r.node_id),
                    "demand_kW" => Float64(r.demand_kW),
                    "cost_Wi" => Float64(r.cost_Wi),
                    "is_root" => Int(r.is_root),
                    "super_node" => node_to_sn[Int(r.node_id)],
                    "bat_kW" => round(get(pipe.phys_sol.x_R_bat, Int(r.node_id), 0.0); digits = 2),
                    "gen_kW" => round(get(pipe.phys_sol.x_R_gen, Int(r.node_id), 0.0); digits = 2),
                    "pv_kW"  => round(get(pipe.phys_sol.x_R_pv,  Int(r.node_id), 0.0); digits = 2)
                ) for r in eachrow(nodes_df)],
                "edges" => [Dict(
                    "id" => Int(r.edge_id),
                    "source" => Int(r.source),
                    "target" => Int(r.target),
                    "is_cut" => Int(r.edge_id) in pipe.best_cfg,
                    "sw_src" => round(get(pipe.phys_sol.x_SW_src, i, 0.0); digits = 1),
                    "sw_dst" => round(get(pipe.phys_sol.x_SW_dst, i, 0.0); digits = 1),
                    "hardened" => round(pipe.phys_sol.x_H[i]; digits = 1)
                ) for (i, r) in enumerate(eachrow(edges_df))],
                "super_nodes" => [Dict(
                    "id" => sn.id,
                    "size" => length(sn.original_nodes),
                    "is_root" => sn.is_root,
                    "demand_kW" => round(sn.demand_kW; digits = 1),
                    "bat_kW" => round(get(pipe.macro_sol.x_R_bat, sn.id, 0.0); digits = 1),
                    "gen_kW" => round(get(pipe.macro_sol.x_R_gen, sn.id, 0.0); digits = 1)
                ) for sn in pipe.super_nodes],
                "reduced_edges" => [Dict(
                    "source" => re.source,
                    "target" => re.target,
                    "original_edge_id" => re.original_edge_id
                ) for re in pipe.reduced_edges],
                "metrics" => Dict(
                    "baseline_shed" => round(base_shed; digits = 2),
                    "pipeline_shed" => round(pipe_shed; digits = 2),
                    "direct_shed"   => isnan(direct_shed) ? nothing : round(direct_shed; digits = 2),
                    "compression_pct" => compression_pct,
                    "shed_avoided_pct" => shed_avoided_pct
                )
            )
            open(joinpath(results_dir, "pipeline_snapshot.json"), "w") do f
                JSON3.write(f, snap)
            end
                        tot_bat = round(sum(values(pipe.phys_sol.x_R_bat)); digits = 1)
            tot_gen = round(sum(values(pipe.phys_sol.x_R_gen)); digits = 1)
            tot_pv  = round(sum(values(pipe.phys_sol.x_R_pv));  digits = 1)
            n_bat_buses = count(>(0.1), values(pipe.phys_sol.x_R_bat))
            n_gen_buses = count(>(0.1), values(pipe.phys_sol.x_R_gen))
            n_sw_lines  = count(i -> get(pipe.phys_sol.x_SW_src, i, 0.0) > 0.5 || get(pipe.phys_sol.x_SW_dst, i, 0.0) > 0.5, 1:nrow(edges_df))
            n_hard      = count(>(0.5), pipe.phys_sol.x_H)
            println("   -> N=60 Portfolio Mix: Bat=$(tot_bat) kW ($(n_bat_buses) buses) | Gen=$(tot_gen) kW ($(n_gen_buses) buses) | PV=$(tot_pv) kW | Switches=$(n_sw_lines) lines | Hardened=$(n_hard) lines")
            snapshot_saved = true
        end
    end

    scaling_df = DataFrame(scaling_rows)
    CSV.write(joinpath(results_dir, "scaling_benchmark.csv"), scaling_df)

    # -------------------------------------------------------------------------
    # PART 2: Granularity Trade-Off Sweep on N = 60 (Rossmann et al. Section 5)
    # -------------------------------------------------------------------------
    println("\n--- Granularity Trade-Off Sweep (N=60, K=$K) ---")
    n60, e60, sc60, bR60, bPV60 = generate_radial_feeder(60, K; seed = 42)
    grid60 = build_direct_grid_data(n60, e60; budget_R = bR60, budget_PV = bPV60)
    base60 = evaluate_physical_solution(grid60, sc60, NamedTuple())

    tradeoff_rows = NamedTuple[]
    for mc in [8, 14, 20, 28, 36]
        pipe = run_pipeline_once(n60, e60, sc60, bR60, bPV60; max_cuts = mc, ce_k = 8, ce_G = 3, seed = 42)
        shed = evaluate_physical_solution(grid60, sc60, pipe.phys_sol)
        avoided = round(100.0 * (base60 - shed) / max(1e-6, base60); digits = 1)
        comp = round(100.0 * (1.0 - pipe.n_super_nodes / 60.0); digits = 1)
        push!(tradeoff_rows, (
            max_cuts = mc,
            super_nodes = pipe.n_super_nodes,
            compression_pct = comp,
            runtime_s = round(pipe.runtime_s; digits = 2),
            true_rmn_shed = round(shed; digits = 2),
            shed_avoided_pct = avoided
        ))
        println("max_cuts=$(lpad(mc, 2)) ($(lpad(pipe.n_super_nodes, 2)) SN, -$(comp)%) | Time=$(round(pipe.runtime_s, digits=2))s | RM_N Shed=$(round(shed, digits=1)) (-$(avoided)%)")
    end

    tradeoff_df = DataFrame(tradeoff_rows)
    CSV.write(joinpath(results_dir, "granularity_tradeoff.csv"), tradeoff_df)

    println("\nBenchmark finished! Files saved in results/.")
end

main()