"""
Isolated worker evaluation for a single candidate switch configuration.
Contracts the graph, projects scenarios (CRN), and solves the reduced two-stage
stochastic program via Benders decomposition.
"""
function evaluate_single_configuration(
    config::Vector{Int},
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    reducer = reduce_topology,
    projector = project_scenarios,
    solver = run_benders,
    max_iter::Int = 30,
    tol::Float64 = 1e-3
)
    super_nodes, reduced_edges, zones, valid_edges_mask = reducer(nodes_df, edges_df, config)
    data = GridData(super_nodes, reduced_edges)
    scenarios = projector(raw_scenarios, zones, valid_edges_mask)
    solution = solver(data, scenarios; max_iter = max_iter, tol = tol)
    return Float64(solution.UB)
end