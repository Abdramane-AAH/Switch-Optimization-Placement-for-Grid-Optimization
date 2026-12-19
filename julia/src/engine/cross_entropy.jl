"""
Stage 0: Cross-Entropy meta-heuristic for selecting candidate switch cut edges
prior to graph contraction. Combines hierarchical balanced bisection seeding
with bridge-criticality importance sampling and optional fixed-cardinality
contraction (`max_cuts`).
"""

function calculate_edge_scores!(nodes_df::DataFrame, edges_df::DataFrame)
    N = nrow(nodes_df)
    node_row = _node_row_map(nodes_df)
    g = SimpleGraph(N)

    for row in eachrow(edges_df)
        add_edge!(g, node_row[Int(row.source)], node_row[Int(row.target)])
    end

    node_value = Float64.(nodes_df.demand_kW) .* Float64.(nodes_df.cost_Wi)
    total_network_value = sum(node_value)
    scores = Vector{Float64}(undef, nrow(edges_df))

    for (idx, row) in enumerate(eachrow(edges_df))
        u = node_row[Int(row.source)]
        v = node_row[Int(row.target)]
        rem_edge!(g, u, v)
        components = connected_components(g)

        if length(components) > 1
            comp_u = findfirst(c -> u in c, components)
            comp_v = findfirst(c -> v in c, components)
            W_u = sum(node_value[i] for i in components[comp_u])
            W_v = sum(node_value[i] for i in components[comp_v])
            scores[idx] = min(W_u, W_v)
        else
            scores[idx] = total_network_value
        end
        add_edge!(g, u, v)
    end

    edges_df.score = scores
    return edges_df
end

"""
Hierarchical balanced bisection heuristic: iteratively splits the largest /
highest-exposure connected component along its most balanced cuttable edge,
preventing oversized fragile clusters on large feeders (100-200+ buses).
"""
function balanced_tree_cuts(nodes_df::DataFrame, edges_df::DataFrame, max_cuts::Int)
    N = nrow(nodes_df)
    node_row = _node_row_map(nodes_df)
    sw_flag  = _col(edges_df, :has_switch_candidate, :is_switch_candidate)

    # Combine load criticality with structural size so zero-load chains are also split
    raw_val = Float64.(nodes_df.demand_kW) .* Float64.(nodes_df.cost_Wi)
    mean_val = max(1.0, sum(raw_val) / max(1, N))
    node_w = raw_val .+ 0.25 * mean_val

    g = SimpleGraph(N)
    cand_pair_to_id = Dict{Tuple{Int, Int}, Int}()
    for (idx, row) in enumerate(eachrow(edges_df))
        u = node_row[Int(row.source)]
        v = node_row[Int(row.target)]
        add_edge!(g, u, v)
        if sw_flag[idx] == 1
            cand_pair_to_id[(min(u, v), max(u, v))] = Int(row.edge_id)
        end
    end

    cuts = Int[]
    used_pairs = Set{Tuple{Int, Int}}()

    for _ in 1:max_cuts
        comps = connected_components(g)
        # Rank components by combined vulnerability (size * weight) to break up mega-clusters first
        order = sortperm([length(c) * sum(node_w[v] for v in c) for c in comps]; rev = true)

        best_pair = nothing
        best_score = -1.0

        for cid in order
            comp = comps[cid]
            length(comp) <= 1 && continue
            comp_set = Set(comp)
            comp_w = sum(node_w[v] for v in comp)

            # BFS spanning tree inside component for O(|comp|) subtree weight computation
            root = comp[1]
            parent = Dict{Int, Int}(root => 0)
            bfs_order = Int[root]
            head = 1
            while head <= length(bfs_order)
                u = bfs_order[head]
                head += 1
                for nb in neighbors(g, u)
                    if nb in comp_set && !haskey(parent, nb)
                        parent[nb] = u
                        push!(bfs_order, nb)
                    end
                end
            end

            sub_w = Dict{Int, Float64}(v => node_w[v] for v in bfs_order)
            for idx in length(bfs_order):-1:2
                v = bfs_order[idx]
                p = parent[v]
                sub_w[p] += sub_w[v]
                pair = (min(p, v), max(p, v))
                if haskey(cand_pair_to_id, pair) && !(pair in used_pairs)
                    sc = min(sub_w[v], comp_w - sub_w[v])
                    if sc > best_score
                        best_score = sc
                        best_pair = pair
                    end
                end
            end

            best_pair !== nothing && break
        end

        best_pair === nothing && break
        rem_edge!(g, best_pair[1], best_pair[2])
        push!(used_pairs, best_pair)
        push!(cuts, cand_pair_to_id[best_pair])
    end

    return cuts
end

function evaluate_batch_parallel(
    configurations::Vector{Vector{Int}},
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    evaluator = evaluate_single_configuration
)
    fn = config -> evaluator(config, nodes_df, edges_df, raw_scenarios)
    costs = nworkers() > 1 ? pmap(fn, configurations) : map(fn, configurations)
    return [isfinite(c) ? Float64(c) : 1e12 for c in costs]
end

function run_cross_entropy(
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    k::Int = 20,
    G::Int = 5,
    max_cuts::Union{Int, Nothing} = nothing,
    budget_R::Float64 = 1_000_000.0,
    budget_PV::Float64 = 250_000.0,
    eval_max_iter::Int = 25,
    final_max_iter::Int = 60,
    eval_time_limit::Float64 = 15.0,
    rho::Float64 = 0.25,
    alpha::Float64 = 0.8,
    seed::Union{Int, Nothing} = nothing,
    evaluator = nothing,
    solver = run_benders,
    verbose::Bool = true
)
    rng = seed === nothing ? Random.default_rng() : MersenneTwister(seed)
    verbose && println("Starting Cross-Entropy search (G=$G, k=$k, max_cuts=$max_cuts, workers=$(nworkers()))")

    scored_edges = calculate_edge_scores!(nodes_df, copy(edges_df))
    sw_flag = _col(scored_edges, :has_switch_candidate, :is_switch_candidate)
    candidate_edges = scored_edges[sw_flag .== 1, :]
    num_candidates = nrow(candidate_edges)

    if num_candidates == 0
        verbose && println("Warning: No candidate switch edges found.")
        return Int[], nothing, SuperNode[]
    end

    eval_fn = if evaluator !== nothing
        evaluator
    else
        (cfg, n, e, sc) -> evaluate_single_configuration(
            cfg, n, e, sc;
            budget_R = budget_R, budget_PV = budget_PV,
            max_iter = eval_max_iter, tol = 1e-3, time_limit = eval_time_limit
        )
    end

    max_score = maximum(candidate_edges.score)
    min_score = minimum(candidate_edges.score)

    p = if max_score > min_score
        0.2 .+ 0.6 .* ((candidate_edges.score .- min_score) ./ (max_score - min_score))
    else
        fill(0.5, num_candidates)
    end

    balanced_seed = max_cuts !== nothing ? balanced_tree_cuts(nodes_df, scored_edges, min(max_cuts, num_candidates)) : Int[]
    if !isempty(balanced_seed)
        bset = Set(balanced_seed)
        for (j, eid) in enumerate(candidate_edges.edge_id)
            if Int(eid) in bset
                p[j] = clamp(p[j] + 0.25, 0.05, 0.95)
            end
        end
    end

    num_elites = max(1, round(Int, rho * k))
    best_config_ids = Int[]
    best_score = Inf

    for g in 1:G
        samples = Vector{Vector{Int}}(undef, k)
        for i in 1:k
            if max_cuts !== nothing
                m = min(max_cuts, num_candidates)
                if g == 1 && i == 1 && !isempty(balanced_seed)
                    samples[i] = copy(balanced_seed)
                elseif g == 1 && i == 2
                    top_idx = sortperm(candidate_edges.score; rev = true)[1:m]
                    samples[i] = Int.(candidate_edges.edge_id[top_idx])
                else
                    sampled_idx = sample(rng, 1:num_candidates, Weights(p), m; replace = false)
                    samples[i] = Int.(candidate_edges.edge_id[sampled_idx])
                end
            else
                current_config = Int[]
                for (j, prob) in enumerate(p)
                    if rand(rng) < prob
                        push!(current_config, Int(candidate_edges.edge_id[j]))
                    end
                end
                samples[i] = current_config
            end
        end

        costs = evaluate_batch_parallel(samples, nodes_df, scored_edges, raw_scenarios; evaluator = eval_fn)

        sorted_indices = sortperm(costs)
        elite_indices = sorted_indices[1:num_elites]
        elite_samples = samples[elite_indices]

        current_best_score = costs[elite_indices[1]]
        if current_best_score < best_score
            best_score = current_best_score
            best_config_ids = elite_samples[1]
        end

        verbose && println("Gen $g/$G | Best local = $(round(current_best_score, digits=2)) | Global = $(round(best_score, digits=2))")

        new_p = zeros(Float64, num_candidates)
        for elite_config in elite_samples
            elite_set = Set(elite_config)
            for (j, edge_id) in enumerate(candidate_edges.edge_id)
                if Int(edge_id) in elite_set
                    new_p[j] += 1.0 / num_elites
                end
            end
        end

        p = clamp.(alpha .* new_p .+ (1.0 - alpha) .* p, 0.05, 0.95)
    end

    final_super_nodes, final_reduced_edges, zones, mask = reduce_topology(nodes_df, scored_edges, best_config_ids)
    internal_edges = extract_internal_edges(scored_edges, zones)
    final_scenarios = project_scenarios(raw_scenarios, zones, mask; internal_edges_per_zone = internal_edges)
    final_data = GridData(final_super_nodes, final_reduced_edges; budget_R = budget_R, budget_PV = budget_PV)
    macro_solution = solver(final_data, final_scenarios; max_iter = final_max_iter, tol = 1e-4)

    return best_config_ids, macro_solution, final_super_nodes
end