"""
Stage 2: Hierarchical Smart Unzipper (Discrete/Continuous Dispatch).
Disaggregates macro-level DER allocations back onto physical buses by solving a
budget-constrained local two-stage stochastic program on each funded super-node.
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

    for sn in super_nodes
        allocated_bat  = get(macro_solution.x_R_bat, sn.id, 0.0)
        allocated_batE = hasproperty(macro_solution, :x_R_batE) ? get(macro_solution.x_R_batE, sn.id, 0.0) : 0.0
        allocated_gen  = get(macro_solution.x_R_gen, sn.id, 0.0)

        if allocated_bat > 0.1 || allocated_gen > 0.1
            verbose && println("Unzipping SuperNode $(sn.id) (Bat=$(round(allocated_bat, digits=1)) kW, Gen=$(round(allocated_gen, digits=1)) kW)")

            # Step A: Extract local physical nodes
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

            # Step B: Extract internal physical edges with local indices (source, target, original_edge_id)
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
                        false
                    ))
                    push!(valid_local_edges_mask, i)
                end
            end

            # Step C: Local resilience budget bounded by macro allocation
            local_budget_R = (allocated_bat * cost_bat_kW) +
                             (allocated_batE * cost_bat_kWh) +
                             (allocated_gen * cost_gen_kW)

            local_data = GridData(
                local_nodes,
                local_edges;
                budget_R  = local_budget_R,
                budget_PV = 0.0
            )

            # Step D: Project scenarios onto local subgraph
            local_zones = [[phys_id] for phys_id in sn.original_nodes]
            local_scenarios = projector(raw_scenarios, local_zones, valid_local_edges_mask)

            # Step E: Local Benders solve
            local_solution = solver(local_data, local_scenarios; max_iter = 30, tol = 1e-3)

            # Step F: Map local decisions back to physical bus IDs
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
        end
    end

    return physical_investments
end