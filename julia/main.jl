using Pkg
Pkg.activate(@__DIR__)

using Distributed
using DataFrames
using GridOptimization

function build_direct_grid_data(nodes_df::DataFrame, edges_df::DataFrame)
    node_ids = hasproperty(nodes_df, :node_id) ? nodes_df.node_id : nodes_df.id
    bat_col  = hasproperty(nodes_df, :has_bat_candidate) ? nodes_df.has_bat_candidate : nodes_df.is_bat_candidate
    gen_col  = hasproperty(nodes_df, :has_gen_candidate) ? nodes_df.has_gen_candidate : nodes_df.is_gen_candidate
    pv_col   = hasproperty(nodes_df, :has_pv_candidate)  ? nodes_df.has_pv_candidate  : nodes_df.is_pv_candidate
    sw_col   = hasproperty(edges_df, :has_switch_candidate) ? edges_df.has_switch_candidate : edges_df.is_switch_candidate

    nodes = [SuperNode(
        Int(node_ids[i]),
        [Int(node_ids[i])],
        nodes_df.is_root[i] == 1,
        Float64(nodes_df.demand_kW[i]),
        Float64(nodes_df.cost_Wi[i]),
        bat_col[i] == 1,
        gen_col[i] == 1,
        pv_col[i]  == 1,
        Float64(nodes_df.max_pv_kW[i])
    ) for i in 1:nrow(nodes_df)]

    edges = [ReducedEdge(
        Int(edges_df.source[e]),
        Int(edges_df.target[e]),
        Int(edges_df.edge_id[e]),
        Float64(edges_df.length_km[e]),
        Float64(edges_df.capacity[e]),
        sw_col[e] == 1
    ) for e in 1:nrow(edges_df)]

    return GridData(nodes, edges)
end

function run_pipeline(
    nodes_path::String,
    edges_path::String,
    scenarios_path::String;
    output_dir::String = joinpath(@__DIR__, "..", "data", "final"),
    direct_threshold::Int = 35,
    n_workers::Int = 4,
    ce_k::Int = 10,
    ce_G::Int = 3
)
    nodes_df = load_nodes(nodes_path)
    edges_df = load_edges(edges_path)
    raw_scenarios = load_raw_scenarios(scenarios_path)

    num_nodes = nrow(nodes_df)
    out_file = joinpath(output_dir, "physical_plan_$(num_nodes)N_$(length(raw_scenarios))S.json")

    if num_nodes <= direct_threshold
        println("Small graph ($num_nodes nodes <= $direct_threshold): running direct HiGHS Benders.")
        grid_data = build_direct_grid_data(nodes_df, edges_df)
        physical_plan = run_benders(grid_data, raw_scenarios; max_iter = 50, tol = 1e-4, verbose = true)
        export_physical_plan(physical_plan, out_file)
    else
        println("Large graph ($num_nodes nodes > $direct_threshold): running Reduce -> Benders -> Unzip pipeline.")
        if nworkers() == 1 && n_workers > 1
            addprocs(n_workers; exeflags = "--project=$(@__DIR__)")
            Distributed.remotecall_eval(Main, workers(), :(using GridOptimization))
        end
        best_config, macro_solution, final_super_nodes = run_cross_entropy(
            nodes_df, edges_df, raw_scenarios; k = ce_k, G = ce_G, verbose = true
        )
        macro_file = joinpath(@__DIR__, "..", "data", "processed", "optimal_macro_$(num_nodes)N.json")
        export_macro_solution(macro_solution, final_super_nodes, best_config, macro_file)
        physical_plan = run_hierarchical_unzipping(
            macro_solution, final_super_nodes, nodes_df, edges_df, raw_scenarios; verbose = true
        )
        export_physical_plan(physical_plan, out_file)
    end

    println("Pipeline completed. Output written to: $out_file")
    return out_file
end

if abspath(PROGRAM_FILE) == @__FILE__
    instance_dir = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "data", "raw", "5N-100S")
    @time run_pipeline(
        joinpath(instance_dir, "nodes.csv"),
        joinpath(instance_dir, "edges.csv"),
        joinpath(instance_dir, "scenarios.json")
    )
end