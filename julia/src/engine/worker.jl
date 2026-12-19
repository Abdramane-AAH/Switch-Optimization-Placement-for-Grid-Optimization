"""
Isolated worker evaluation for a single candidate switch configuration.
Contracts the graph, projects scenarios with internal-fault propagation (CRN),
and solves the reduced two-stage stochastic program via Benders decomposition.
"""
function evaluate_single_configuration(
    config::Vector{Int},
    nodes_df::DataFrame,
    edges_df::DataFrame,
    raw_scenarios;
    budget_R::Float64 = 1_000_000.0,
    budget_PV::Float64 = 250_000.0,
    reducer = reduce_topology,
    projector = project_scenarios,
    solver = run_benders,
    max_iter::Int = 30,
    tol::Float64 = 1e-3,
    time_limit::Float64 = Inf
)
    super_nodes, reduced_edges, zones, valid_edges_mask = reducer(nodes_df, edges_df, config)
    data = GridData(super_nodes, reduced_edges; budget_R = budget_R, budget_PV = budget_PV)
    scenarios = if projector === project_scenarios
        internal_edges = extract_internal_edges(edges_df, zones)
        projector(raw_scenarios, zones, valid_edges_mask; internal_edges_per_zone = internal_edges)
    else
        projector(raw_scenarios, zones, valid_edges_mask)
    end
    solution = if solver === run_benders
        solver(data, scenarios; max_iter = max_iter, tol = tol, time_limit = time_limit)
    else
        solver(data, scenarios; max_iter = max_iter, tol = tol)
    end
    return Float64(solution.UB)
end