using JuMP, Gurobi

function solve_subproblem(grid_data, scenario, x_val)
    model = Model(Gurobi.Optimizer)
    set_silent(model)
    
    n = nv(grid_data.graph)
    edges_list = collect(edges(grid_data.graph))
    
    @variable(model, f[1:n, 1:n] >= 0)
    @variable(model, v[1:n] >= 0)
    
    # Capacité des lignes
    for edge in edges_list
        i, j = src(edge), dst(edge)
        status = scenario.line_status[edge] ? 1.0 : 0.0
        @constraint(model, f[i,j] <= grid_data.line_capacities[i,j] * status)
    end
    
    # --- LA SYNTAXE CORRECTE (SANS BOUCLE FOR AUTOUR) ---
    @constraint(model, flow_bal[i in 1:n], 
        sum(f[j, i] for j in inneighbors(grid_data.graph, i); init=0.0) - 
        sum(f[i, j] for j in outneighbors(grid_data.graph, i); init=0.0) + 
        v[i] == 10.0 * (1.0 - x_val[i])
    )

    @objective(model, Min, sum(grid_data.nodes_priority[i] * v[i] for i in 1:n))
    
    optimize!(model)
    return objective_value(model), dual.(model[:flow_bal])
end