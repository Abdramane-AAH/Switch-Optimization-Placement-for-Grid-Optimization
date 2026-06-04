using JuMP, Gurobi

function build_master_problem(data::GridData)
    model = Model(() -> Gurobi.Optimizer(GRB_ENV))
    set_optimizer_attribute(model, "OutputFlag", 0)

    N, E = length(data.nodes), length(data.edges)
    bat_c = [i for i in 1:N if data.nodes[i].has_bat_candidate]
    gen_c = [i for i in 1:N if data.nodes[i].has_gen_candidate]
    pv_c  = [i for i in 1:N if data.nodes[i].has_pv_candidate]
    sw_c  = [e for e in 1:E if data.edges[e].has_switch_candidate]

    @variable(model, x_bat_kW[bat_c] >= 0)
    @variable(model, x_bat_kWh[bat_c] >= 0)
    @variable(model, x_gen_kW[gen_c] >= 0)
    @variable(model, x_pv_kW[pv_c] >= 0)
    
    # Rétablissement des variables binaires (Premier stade)
    @variable(model, x_H[1:E], Bin)
    @variable(model, x_SW[sw_c], Bin)
    @variable(model, theta >= 0)

    # 1. On définit la somme des investissements (CAPEX)
    # L'ajout de init=0.0 permet de gérer les cas où bat_c, gen_c ou sw_c sont vides
    invest_R = sum(data.cost_bat_kW * x_bat_kW[i] + data.cost_bat_kWh * x_bat_kWh[i] for i in bat_c; init=0.0) +
               sum(data.cost_gen_kW * x_gen_kW[i] for i in gen_c; init=0.0) +
               sum(data.cost_switch * x_SW[e] for e in sw_c; init=0.0) +
               sum(data.cost_harden_km * data.edges[e].length_km * x_H[e] for e in 1:E; init=0.0)

    # 1. Contrainte de budget PV (avec init=0.0)
    @constraint(model, sum(x_pv_kW[i] for i in pv_c; init=0.0) * 1500.0 <= data.budget_PV)

    # 2. Capacité physique PV
    @constraint(model, c_max_pv[i in pv_c], x_pv_kW[i] <= data.nodes[i].max_pv_kW)

    # 3. Objectif complet (avec init=0.0 pour le PV)
    @objective(model, Min, invest_R + sum(x_pv_kW[i] * 1500.0 for i in pv_c; init=0.0) + theta)

    # Budget Résilience
    @constraint(model, invest_R <= data.budget_R)


    return model, x_bat_kW, x_bat_kWh, x_gen_kW, x_pv_kW, x_H, x_SW, theta
end

function run_benders(data::GridData, scenarios; max_iter=50, tol=1e-4)
    master, x_bat, x_batE, x_gen, x_pv, x_H, x_SW, theta = build_master_problem(data)
    K = length(scenarios)
    
    # On récupère les axes pour éviter les erreurs d'indexation
    ids_bat = axes(x_bat, 1)
    ids_gen = axes(x_gen, 1)
    ids_pv  = axes(x_pv, 1)
    ids_sw  = axes(x_SW, 1)
    ids_H   = 1:length(data.edges)

    for iter in 1:max_iter
        optimize!(master)
        
        # Valeurs actuelles du Master
        v_bat  = Dict(i => value(x_bat[i])  for i in ids_bat)
        v_batE = Dict(i => value(x_batE[i]) for i in ids_bat)
        v_gen  = Dict(i => value(x_gen[i])  for i in ids_gen)
        v_pv   = Dict(i => value(x_pv[i])   for i in ids_pv)
        v_H    = value.(x_H)
        v_SW   = Dict(e => value(x_SW[e])   for e in ids_sw)

        # Initialisation des accumulateurs de résultats
        total_obj = 0.0
        g_bat_kW  = Dict(i => 0.0 for i in ids_bat)
        g_bat_kWh = Dict(i => 0.0 for i in ids_bat)
        g_gen     = Dict(i => 0.0 for i in ids_gen)
        g_pv      = Dict(i => 0.0 for i in ids_pv)
        g_H       = zeros(length(ids_H))
        g_SW      = Dict(e => 0.0 for e in ids_sw)

        # Résolution des sous-problèmes (Second Stade)
        for sc in scenarios
            res = solve_subproblem(data, sc, v_bat, v_batE, v_gen, v_pv, v_H, v_SW)
            
            total_obj += res.obj / K
            
            # Accumulation des gradients (poids 1/K pour la moyenne attendue)
            for i in ids_bat
                g_bat_kW[i]  += res.d_bat_kW[i]  / K
                g_bat_kWh[i] += res.d_bat_kWh[i] / K
            end
            for i in ids_gen
                g_gen[i] += res.d_gen[i] / K
            end
            for i in ids_pv
                g_pv[i] += res.d_pv[i] / K
            end
            for e in ids_H
                g_H[e] += res.d_H[e] / K
            end
            for e in ids_sw
                g_SW[e] += res.d_SW[e] / K
            end
        end

        current_theta = value(theta)
        println("Iter $iter : Master Theta = $(round(current_theta,2)) | Recours Moyen = $(round(total_obj,2))")

        # --- AJOUT DE LA COUPE DE BENDERS COMPLÈTE ---
        # On utilise init=0.0 pour chaque sum au cas où une catégorie de candidat est vide
        @constraint(master, theta >= total_obj + 
            sum(g_bat_kW[i]  * (x_bat[i]  - v_bat[i])  for i in ids_bat;  init=0.0) +
            sum(g_bat_kWh[i] * (x_batE[i] - v_batE[i]) for i in ids_bat;  init=0.0) +
            sum(g_gen[i]     * (x_gen[i]  - v_gen[i])  for i in ids_gen;  init=0.0) +
            sum(g_pv[i]      * (x_pv[i]   - v_pv[i])   for i in ids_pv;   init=0.0) +
            sum(g_H[e]       * (x_H[e]    - v_H[e])    for e in ids_H;    init=0.0) +
            sum(g_SW[e]      * (x_SW[e]   - v_SW[e])   for e in ids_sw;   init=0.0)
        )

        # Test de convergence
        if abs(total_obj - current_theta) < tol
            println("✅ Convergence atteinte !")
            break
        end
    end
end