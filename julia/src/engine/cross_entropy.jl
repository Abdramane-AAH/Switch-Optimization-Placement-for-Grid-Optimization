"""
Stage 0: Cross-Entropy meta-heuristic for selecting candidate switch cut edges
prior to graph contraction. Supports optional fixed-cardinality contraction
(`max_cuts`) to bound the reduced graph size to `<= max_cuts + 1` super-nodes.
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

    num_elites = max(1, round(Int, rho * k))
    best_config_ids = Int[]
    best_score = Inf

    for g in 1:G
        samples = Vector{Vector{Int}}(undef, k)
        for i in 1:k
            if max_cuts !== nothing
                m = min(max_cuts, num_candidates)
                if i == 1 && g == 1
                    # Always seed generation 1 with the deterministic top-m bridge-criticality edges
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
    final_scenarios = project_scenarios(raw_scenarios, zones, mask)
    final_data = GridData(final_super_nodes, final_reduced_edges; budget_R = budget_R, budget_PV = budget_PV)
    macro_solution = if solver === run_benders
        solver(final_data, final_scenarios; max_iter = final_max_iter, tol = 1e-4)
    else
        solver(final_data, final_scenarios; max_iter = final_max_iter, tol = 1e-4)
    end

    return best_config_ids, macro_solution, final_super_nodes
end