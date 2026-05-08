function calculate_edge_scores!(nodes_df::DataFrame, edges_df::DataFrame)
    N = nrow(nodes_df)
    g = SimpleGraph(N)
    
    for row in eachrow(edges_df)
        add_edge!(g, row.source, row.target)
    end
    
    node_value = nodes_df.demand_kW .* nodes_df.cost_Wi
    total_network_value = sum(node_value)
    scores = Float64[]
    
    for row in eachrow(edges_df)
        u, v = row.source, row.target
        rem_edge!(g, u, v)
        components = connected_components(g)
        
        if length(components) > 1
            comp_u = findfirst(c -> u in c, components)
            comp_v = findfirst(c -> v in c, components)
            W_u = sum(node_value[i] for i in components[comp_u])
            W_v = sum(node_value[i] for i in components[comp_v])
            push!(scores, min(W_u, W_v))
        else
            push!(scores, total_network_value)
        end
        add_edge!(g, u, v)
    end
    
    edges_df.score = scores
    return edges_df
end

function evaluate_batch_parallel(configurations::Vector{Vector{Int}}, nodes_df::DataFrame, edges_df::DataFrame, raw_scenarios)
    costs = pmap(config -> evaluate_single_configuration(config, nodes_df, edges_df, raw_scenarios), configurations)
    return [c == Inf ? 1e12 : c for c in costs]
end