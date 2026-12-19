"""
Stage 1: Deterministic topological graph contraction.
Contracts unswitched connected components into `SuperNode` aggregates while
conserving total demand, demand-weighted criticality (`sum(d_i * W_i)`), and
candidate resource availability.
"""
function reduce_topology(nodes_df::DataFrame, edges_df::DataFrame, config_edge_ids::Vector{Int})
    N = nrow(nodes_df)
    node_ids = Int.(_col(nodes_df, :node_id, :id))
    node_row = _node_row_map(nodes_df)
    config_set = Set{Int}(config_edge_ids)

    g_fractured = SimpleGraph(N)

    for row in eachrow(edges_df)
        if !(Int(row.edge_id) in config_set)
            add_edge!(g_fractured, node_row[Int(row.source)], node_row[Int(row.target)])
        end
    end

    row_zones = connected_components(g_fractured)
    num_super_nodes = length(row_zones)

    row_to_supernode = zeros(Int, N)
    zones = Vector{Vector{Int}}(undef, num_super_nodes)
    for (super_id, rzone) in enumerate(row_zones)
        zones[super_id] = [node_ids[r] for r in rzone]
        for r in rzone
            row_to_supernode[r] = super_id
        end
    end

    bat_col = _col(nodes_df, :has_bat_candidate, :is_bat_candidate)
    gen_col = _col(nodes_df, :has_gen_candidate, :is_gen_candidate)
    pv_col  = _col(nodes_df, :has_pv_candidate,  :is_pv_candidate)

    super_nodes = Vector{SuperNode}(undef, num_super_nodes)
    for (super_id, rzone) in enumerate(row_zones)
        total_demand = sum(Float64(nodes_df.demand_kW[r]) for r in rzone)
        weighted_val = sum(Float64(nodes_df.demand_kW[r]) * Float64(nodes_df.cost_Wi[r]) for r in rzone)
        eff_cost_Wi  = total_demand > 0.0 ? (weighted_val / total_demand) : 0.0

        is_root = any(nodes_df.is_root[r] == 1 for r in rzone)
        can_bat = any(bat_col[r] == 1 for r in rzone)
        can_gen = any(gen_col[r] == 1 for r in rzone)
        can_pv  = any(pv_col[r] == 1 for r in rzone)
        max_pv  = sum(Float64(nodes_df.max_pv_kW[r]) for r in rzone)

        super_nodes[super_id] = SuperNode(
            super_id, zones[super_id], is_root,
            total_demand, eff_cost_Wi,
            can_bat, can_gen, can_pv, max_pv
        )
    end

    reduced_edges = Vector{ReducedEdge}()
    valid_edges_mask = Int[]

    for (i, row) in enumerate(eachrow(edges_df))
        if Int(row.edge_id) in config_set
            src_super = row_to_supernode[node_row[Int(row.source)]]
            dst_super = row_to_supernode[node_row[Int(row.target)]]

            if src_super != dst_super
                push!(reduced_edges, ReducedEdge(
                    src_super,
                    dst_super,
                    Int(row.edge_id),
                    Float64(row.length_km),
                    Float64(row.capacity),
                    true
                ))
                push!(valid_edges_mask, i)
            end
        end
    end

    return super_nodes, reduced_edges, zones, valid_edges_mask
end

"""
Return, for each super-node zone, the row indices in `edges_df` of physical
lines whose both endpoints lie inside that zone (internal unswitched lines).
"""
function extract_internal_edges(edges_df::DataFrame, zones::Vector{Vector{Int}})
    node_to_zone = Dict{Int, Int}()
    for (z_id, zone) in enumerate(zones)
        for nid in zone
            node_to_zone[nid] = z_id
        end
    end

    internal = [Int[] for _ in 1:length(zones)]
    for (i, row) in enumerate(eachrow(edges_df))
        z_src = get(node_to_zone, Int(row.source), 0)
        z_dst = get(node_to_zone, Int(row.target), 0)
        if z_src > 0 && z_src == z_dst
            push!(internal[z_src], i)
        end
    end
    return internal
end