# julia/src/loader.jl

using Graphs, DataFrames, CSV

struct GridData
    graph::SimpleDiGraph
    nodes_priority::Vector{Float64}
    line_capacities::Matrix{Float64}
    budget::Float64
end

function load_network_data(nodes_path::String, edges_path::String)
    df_nodes = CSV.read(nodes_path, DataFrame)
    df_edges = CSV.read(edges_path, DataFrame)
    
    n = nrow(df_nodes)
    g = SimpleDiGraph(n)
    caps = zeros(n, n)
    
    for row in eachrow(df_edges)
        add_edge!(g, row.from, row.to)
        caps[row.from, row.to] = Float64(row.capacity)
    end
    
    return GridData(g, Vector{Float64}(df_nodes.priority), caps, 100000.0)
end