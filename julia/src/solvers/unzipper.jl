"""
Stage 2: Hierarchical Smart Unzipper.
Disaggregates macro-level DER, switch, and hardening decisions back onto
physical buses and edges by solving a budget-constrained local two-stage
stochastic program on each funded multi-node super-node (allowing local
sectionalizing switches, batteries, generators, and hardening).
"""
function run_hierarchical_unzipping(
    macro_solution,
    super_nodes::Vector{SuperNode},
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    solver = run_benders,
    projector = project_scenarios,
    verbose::Bool = false
)
    physical_investments = Dict{String, Any}[]

    defaults     = GridData(SuperNode[], ReducedEdge[])
    cost_bat_kW  = defaults.cost_bat_kW
    cost_bat_kWh = defaults.cost_bat_kWh
    cost_gen_kW  = defaults.cost_gen_kW

    node_row = _node_row_map(nodes_df)
    bat_col  = _col(nodes_df, :has_bat_candidate, :is_bat_candidate)
    gen_col  = _col(nodes_df, :has_gen_candidate, :is_gen_candidate)
    pv_col   = _col(nodes_df, :has_pv_candidate,  :is_pv_candidate)
    sw_col   = _col(edges_df, :has_switch_candidate, :is_switch_candidate)

    for sn in super_nodes
        allocated_bat  = get(macro_solution.x_R_bat, sn.id, 0.0)
        allocated_batE = hasproperty(macro_solution, :x_R_batE) ? get(macro_solution.x_R_batE, sn.id, 0.0) : 0.0
        allocated_gen  = get(macro_solution.x_R_gen, sn.id, 0.0)

        if allocated_bat > 0.1 || allocated_gen > 0.1
            if length(sn.original_nodes) == 1
                phys_id = sn.original_nodes[1]
                if allocated_bat > 0.1
                    inv = Dict{String, Any}(
                        "node_id"     => phys_id,
                        "type"        => "Battery",
                        "capacity_kW" => round(allocated_bat, digits = 2)
                    )
                    if allocated_batE > 0.1
                        inv["energy_kWh"] = round(allocated_batE, digits = 2)
                    end
                    push!(physical_investments, inv)
                end
                if allocated_gen > 0.1
                    push!(physical_investments, Dict{String, Any}(
                        "node_id"     => phys_id,
                        "type"        => "Generator",
                        "capacity_kW" => round(allocated_gen, digits = 2)
                    ))
                end
                continue
            end

            verbose && println("Unzipping SuperNode $(sn.id) ($(length(sn.original_nodes)) buses | Bat=$(round(allocated_bat, digits=1)) kW, Gen=$(round(allocated_gen, digits=1)) kW)")

            local_nodes = Vector{SuperNode}(undef, length(sn.original_nodes))
            local_to_phys = Dict{Int, Int}()
            phys_to_local = Dict{Int, Int}()

            for (local_id, phys_id) in enumerate(sn.original_nodes)
                local_to_phys[local_id] = phys_id
                phys_to_local[phys_id]  = local_id
                r = node_row[phys_id]

                local_nodes[local_id] = SuperNode(
                    local_id,
                    [phys_id],
                    nodes_df.is_root[r] == 1,
                    Float64(nodes_df.demand_kW[r]),
                    Float64(nodes_df.cost_Wi[r]),
                    bat_col[r] == 1,
                    gen_col[r] == 1,
                    pv_col[r]  == 1,
                    Float64(nodes_df.max_pv_kW[r])
                )
            end

            local_edges = Vector{ReducedEdge}()
            valid_local_edges_mask = Int[]

            for (i, row) in enumerate(eachrow(edges_df))
                src_phys = Int(row.source)
                dst_phys = Int(row.target)
                if haskey(phys_to_local, src_phys) && haskey(phys_to_local, dst_phys)
                    push!(local_edges, ReducedEdge(
                        phys_to_local[src_phys],
                        phys_to_local[dst_phys],
                        Int(row.edge_id),
                        Float64(row.length_km),
                        Float64(row.capacity),
                        sw_col[i] == 1
                    ))
                    push!(valid_local_edges_mask, i)
                end
            end

            local_budget_R = (allocated_bat * cost_bat_kW) +
                             (allocated_batE * cost_bat_kWh) +
                             (allocated_gen * cost_gen_kW)

            local_data = GridData(
                local_nodes,
                local_edges;
                budget_R  = local_budget_R,
                budget_PV = 0.0
            )

            local_zones = [[phys_id] for phys_id in sn.original_nodes]
            local_scenarios = projector(raw_scenarios, local_zones, valid_local_edges_mask)
            local_solution = solver(local_data, local_scenarios; max_iter = 30, tol = 1e-3)

            for local_id in 1:length(local_nodes)
                bat_val  = get(local_solution.x_R_bat, local_id, 0.0)
                batE_val = hasproperty(local_solution, :x_R_batE) ? get(local_solution.x_R_batE, local_id, 0.0) : 0.0
                gen_val  = get(local_solution.x_R_gen, local_id, 0.0)
                phys_id  = local_to_phys[local_id]

                if bat_val > 0.1
                    inv = Dict{String, Any}(
                        "node_id"     => phys_id,
                        "type"        => "Battery",
                        "capacity_kW" => round(bat_val, digits = 2)
                    )
                    if batE_val > 0.1
                        inv["energy_kWh"] = round(batE_val, digits = 2)
                    end
                    push!(physical_investments, inv)
                end

                if gen_val > 0.1
                    push!(physical_investments, Dict{String, Any}(
                        "node_id"     => phys_id,
                        "type"        => "Generator",
                        "capacity_kW" => round(gen_val, digits = 2)
                    ))
                end
            end

            if hasproperty(local_solution, :x_SW_src) && hasproperty(local_solution, :x_SW_dst)
                for (e_idx, edge) in enumerate(local_edges)
                    sw_s = get(local_solution.x_SW_src, e_idx, 0.0)
                    sw_d = get(local_solution.x_SW_dst, e_idx, 0.0)
                    if sw_s > 0.5 || sw_d > 0.5
                        push!(physical_investments, Dict{String, Any}(
                            "edge_id" => edge.original_edge_id,
                            "type"    => "Switch",
                            "sw_src"  => round(sw_s, digits = 1),
                            "sw_dst"  => round(sw_d, digits = 1)
                        ))
                    end
                end
            end

            if hasproperty(local_solution, :x_H)
                for (e_idx, edge) in enumerate(local_edges)
                    if e_idx <= length(local_solution.x_H) && local_solution.x_H[e_idx] > 0.5
                        push!(physical_investments, Dict{String, Any}(
                            "edge_id" => edge.original_edge_id,
                            "type"    => "Hardening",
                            "value"   => 1.0
                        ))
                    end
                end
            end
        end
    end

    return physical_investments
end

"""
Reconstruct a complete physical first-stage investment vector on the full
unreduced graph (switches, hardening, batteries, generators, and PV) so it can
be directly evaluated in the exact full-network recourse model `RM_N`.
"""
function reconstruct_physical_solution(
    macro_solution,
    super_nodes::Vector{SuperNode},
    reduced_edges::Vector{ReducedEdge},
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    solver = run_benders,
    projector = project_scenarios,
    verbose::Bool = false
)
    N = nrow(nodes_df)
    E = nrow(edges_df)
    node_row = _node_row_map(nodes_df)
    edge_id_to_row = Dict{Int, Int}(Int(edges_df.edge_id[e]) => e for e in 1:E)

    investments = run_hierarchical_unzipping(
        macro_solution, super_nodes, nodes_df, edges_df, raw_scenarios;
        solver = solver, projector = projector, verbose = verbose
    )

    x_R_bat  = Dict{Int, Float64}(i => 0.0 for i in 1:N)
    x_R_batE = Dict{Int, Float64}(i => 0.0 for i in 1:N)
    x_R_gen  = Dict{Int, Float64}(i => 0.0 for i in 1:N)
    x_R_pv   = Dict{Int, Float64}(i => 0.0 for i in 1:N)
    x_SW_src = Dict{Int, Float64}(e => 0.0 for e in 1:E)
    x_SW_dst = Dict{Int, Float64}(e => 0.0 for e in 1:E)
    x_H      = zeros(Float64, E)

    for inv in investments
        if inv["type"] == "Battery"
            r = node_row[Int(inv["node_id"])]
            x_R_bat[r]  += Float64(inv["capacity_kW"])
            x_R_batE[r] += Float64(get(inv, "energy_kWh", inv["capacity_kW"]))
        elseif inv["type"] == "Generator"
            r = node_row[Int(inv["node_id"])]
            x_R_gen[r]  += Float64(inv["capacity_kW"])
        elseif inv["type"] == "Switch"
            phys_e = edge_id_to_row[Int(inv["edge_id"])]
            x_SW_src[phys_e] = max(x_SW_src[phys_e], Float64(inv["sw_src"]))
            x_SW_dst[phys_e] = max(x_SW_dst[phys_e], Float64(inv["sw_dst"]))
        elseif inv["type"] == "Hardening"
            phys_e = edge_id_to_row[Int(inv["edge_id"])]
            x_H[phys_e] = 1.0
        end
    end

    if hasproperty(macro_solution, :x_R_pv)
        for sn in super_nodes
            alloc_pv = get(macro_solution.x_R_pv, sn.id, 0.0)
            if alloc_pv > 1e-6 && sn.max_pv_kW > 1e-6
                ratio = min(1.0, alloc_pv / sn.max_pv_kW)
                for phys_id in sn.original_nodes
                    r = node_row[phys_id]
                    x_R_pv[r] = ratio * Float64(nodes_df.max_pv_kW[r])
                end
            end
        end
    end

    for (red_idx, red_edge) in enumerate(reduced_edges)
        phys_e = edge_id_to_row[red_edge.original_edge_id]
        if hasproperty(macro_solution, :x_SW_src)
            x_SW_src[phys_e] = max(x_SW_src[phys_e], get(macro_solution.x_SW_src, red_idx, 0.0))
        end
        if hasproperty(macro_solution, :x_SW_dst)
            x_SW_dst[phys_e] = max(x_SW_dst[phys_e], get(macro_solution.x_SW_dst, red_idx, 0.0))
        end
        if hasproperty(macro_solution, :x_H) && red_idx <= length(macro_solution.x_H)
            x_H[phys_e] = max(x_H[phys_e], Float64(macro_solution.x_H[red_idx]))
        end
    end

    return (
        x_R_bat     = x_R_bat,
        x_R_batE    = x_R_batE,
        x_R_gen     = x_R_gen,
        x_R_pv      = x_R_pv,
        x_SW_src    = x_SW_src,
        x_SW_dst    = x_SW_dst,
        x_H         = x_H,
        investments = investments
    )
end