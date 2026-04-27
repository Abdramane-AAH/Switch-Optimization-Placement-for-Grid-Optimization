using JuMP, Gurobi

function build_master_problem(grid_data)
    model = Model(Gurobi.Optimizer)
    
    n = nv(grid_data.graph)
    @variable(model, x[1:n], Bin)
    @variable(model, theta >= 0) # Variable d'approximation du second stade
    
    # Budget
    unit_cost = 50.0
    @constraint(model, budget, sum(unit_cost * x[i] for i in 1:n) <= grid_data.budget)
    
    # 1 unité de délestage coûte 1000 fois plus qu'un euro d'investissement
    @objective(model, Min, sum(unit_cost * x[i] for i in 1:n) + 1000.0 * theta)
    
    return model, x, theta
end