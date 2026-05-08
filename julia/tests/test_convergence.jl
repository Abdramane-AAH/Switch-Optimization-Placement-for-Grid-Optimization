# julia/tests/test_convergence.jl
using JuMP, Gurobi, Test

# 1. ENVIRONNEMENT GUROBI GLOBAL
const GRB_ENV = Gurobi.Env()

include("../src/loader.jl")
include("../src/recourse_RMN.jl")
include("../src/model_IMN.jl")

function setup_integration_test()
    # Création d'un cas simple : Source -> Ligne fragile (1-2) -> Charge + Batterie (Nœud 2)
    nodes = [
        SuperNode(1, true, 0.0, 0.0, 0.0, false, false, false, 0.0),
        # On met un coût de délestage (cost_Wi) à 5000.0 $ / kW
        SuperNode(2, false, 100.0, 5000.0, 0.0, true, false, false, 0.0)
    ]
    edges = [
        ReducedEdge(1, 2, 10.0, 500.0, 1.0, true) # Ligne qui tombe tjs en panne
    ]
    # Budget et coûts cohérents
    return GridData(nodes, edges, 10000.0, 0.0, 371.0, 500.0, 200.0, 50000.0, 1000000.0)
end

function run_integration_check()
    data = setup_integration_test()
    
    # 2. INITIALISATION MASTER
    master, x_bat, x_batE, x_gen, x_pv, x_H, x_SW, theta = build_master_problem(data)
    
    # Scénario : La ligne 1-2 est coupée (0.0)
    toy_scenario = (
        edge_status = [0.0], 
        node_status = [1.0, 1.0], 
        pv_availability = Dict{Int, Float64}(1=>0.0, 2=>0.0)
    )

    println("\n=== DÉBUT DU TEST D'INTÉGRATION (BENDERS) ===")

    for iter in 1:10
        optimize!(master)
        
        # --- CORRECTION ICI : Extraction propre des indices (Int) ---
        # On utilise axes(variable, 1) pour obtenir les IDs réels (ex: [2] pour bat)
        ids_bat = axes(x_bat, 1)
        v_bat   = Dict(i => value(x_bat[i]) for i in ids_bat)
        v_batE  = Dict(i => value(x_batE[i]) for i in ids_bat)
        
        ids_gen = axes(x_gen, 1)
        v_gen   = Dict(i => value(x_gen[i]) for i in ids_gen)
        
        ids_pv  = axes(x_pv, 1)
        v_pv    = Dict(i => value(x_pv[i]) for i in ids_pv)
        
        v_H     = value.(x_H)
        
        ids_sw  = axes(x_SW, 1)
        v_SW    = Dict(e => value(x_SW[e]) for e in ids_sw)

        # 3. APPEL DU RECOURS
        res = solve_subproblem(data, toy_scenario, v_bat, v_batE, v_gen, v_pv, v_H, v_SW)
        
        current_theta = value(theta)
        println("Iter $iter : Master Theta = $(round(current_theta, digits=2)) | Recours Réel = $(res.obj)")

        if abs(res.obj - current_theta) < 1e-2
            println("✅ SUCCÈS : Convergence atteinte.")
            println("Investissement Batterie : $(get(v_bat, 2, 0.0)) kW")
            break
        end

        # 4. AJOUT DE LA COUPE DE BENDERS
        # Utilisation des IDs (Int) pour indexer res.d_bat_kW qui est un Dict/Vector
        @constraint(master, theta >= res.obj + 
            sum(res.d_bat_kW[i]  * (x_bat[i]  - v_bat[i])  for i in ids_bat;  init=0.0) +
            sum(res.d_bat_kWh[i] * (x_batE[i] - v_batE[i]) for i in ids_bat;  init=0.0) +
            sum(res.d_H[e]       * (x_H[e]    - v_H[e])    for e in 1:length(v_H); init=0.0)
        )
    end
end

run_integration_check()