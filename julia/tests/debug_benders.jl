include(joinpath(@__DIR__, "..", "src", "loader.jl"))
include(joinpath(@__DIR__, "..", "src", "recourse_RMN.jl"))
include(joinpath(@__DIR__, "..", "src", "model_IMN.jl"))

# Copie de make_test_grid
function make_test_grid(;
    demand::Float64   = 100.0,
    capacity::Float64 = 500.0,
    budget_R::Float64  = 1e6,
    budget_H::Float64  = 5e5,
    budget_SW::Float64 = 2e5
)
    nodes = [
        SuperNode(1, 0.0,   0.0, 0.0,  false, false),
        SuperNode(2, demand, 1.0, 0.05, true,  false),
        SuperNode(3, demand, 1.0, 0.05, false, true),
        SuperNode(4, demand, 1.0, 0.05, false, false),
    ]
    edges = [
        ReducedEdge(1, 2, capacity, 0.0,  true),
        ReducedEdge(2, 3, capacity, 0.05, false),
        ReducedEdge(3, 4, capacity, 0.05, false),
    ]
    N = length(nodes)
    E = length(edges)
    cost_unit_R  = fill(371.0,       N)
    cost_unit_H  = fill(1_000_000.0, E)
    cost_unit_SW = fill(50_000.0,    E)
    return GridData(nodes, edges, budget_R, budget_H, budget_SW,
                    cost_unit_R, cost_unit_H, cost_unit_SW)
end

grid   = make_test_grid()
result = run_benders(grid, 20; max_iter=100, tol=1e-3)
println("LB = $(result.LB), UB = $(result.UB)")