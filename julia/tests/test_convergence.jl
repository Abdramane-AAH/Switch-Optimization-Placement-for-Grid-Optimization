# julia/tests/test_convergence.jl
using JuMP, Gurobi, Test

const GRB_ENV = Gurobi.Env()

# Importation avec la nouvelle architecture
include("../src/types.jl")
include("../src/loader.jl")
include("../src/recourse_RMN.jl") # Ajuste le chemin si besoin
include("../src/model_IMN.jl")   # Ajuste le chemin si besoin

function setup_integration_test()
    # Ajout de original_nodes (Vector{Int}) et suppression de prob_failure
    nodes = [
        SuperNode(1, [1], true, 0.0, 0.0, false, false, false, 0.0),   
        SuperNode(2, [2, 3], false, 100.0, 5000.0, true, false, false, 0.0) 
    ]
    # Ajout du edge_id (101) et suppression de prob_failure
    edges = [
        ReducedEdge(101, 1, 2, 10.0, 500.0, true) 
    ]
    
    # Utilisation des nouveaux coûts SOTA pour le test
    return GridData(nodes, edges, 2000000.0, 0.0, 371.0, 185.0, 2240.0, 50000.0, 1000000.0)
end

function run_integration_check()
    data = setup_integration_test()
    master, x_bat, x_batE, x_gen, x_pv, x_H, x_SW, theta = build_master_problem(data)
    
    toy_scenario = (
        edge_status = [0.0], 
        node_status = [1.0, 1.0], 
        pv_availability = Dict{Int, Float64}(1=>0.0, 2=>0.0)
    )

    println("\n=== DÉBUT DU TEST D'INTÉGRATION (BENDERS) ===")

    ids_bat = axes(x_bat, 1)
    ids_batE = axes(x_batE, 1)
    ids_H = 1:length(data.edges)

    for iter in 1:10
        optimize!(master)
        
        v_bat  = Dict(i => value(x_bat[i]) for i in ids_bat)
        v_batE = Dict(i => value(x_batE[i]) for i in ids_batE)
        v_gen  = Dict(i => value(x_gen[i]) for i in axes(x_gen, 1))
        v_pv   = Dict(i => value(x_pv[i]) for i in axes(x_pv, 1))
        v_H    = value.(x_H)
        v_SW   = Dict(e => value(x_SW[e]) for e in axes(x_SW, 1))

        res = solve_subproblem(data, toy_scenario, v_bat, v_batE, v_gen, v_pv, v_H, v_SW)
        
        current_theta = value(theta)
        println("Iter $iter : Master Theta = $(round(current_theta, digits=2)) | Recours Réel = $(round(res.obj, digits=2))")

        if abs(res.obj - current_theta) < 1e-2
            println("✅ SUCCÈS : Convergence atteinte.")
            println("Investissement Batterie : $(get(v_bat, 2, 0.0)) kW")
            break
        end

        @constraint(master, theta >= res.obj + 
            sum(res.d_bat_kW[i]  * (x_bat[i]  - v_bat[i])  for i in ids_bat;  init=0.0) +
            sum(res.d_bat_kWh[i] * (x_batE[i] - v_batE[i]) for i in ids_batE; init=0.0) +
            sum(res.d_H[e]       * (x_H[e]    - v_H[e])    for e in ids_H;    init=0.0)
        )
    end
end

run_integration_check()