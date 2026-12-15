using JuMP, HiGHS

function build_master_problem(data::GridData)
    # Remplacement de Gurobi par HiGHS
    model = Model(HiGHS.Optimizer)
    set_silent(model) # Coupe les logs de manière agnostique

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
    
    # MODIF 1 : Deux variables de switchs par ligne candidate
    @variable(model, x_SW_src[sw_c], Bin)
    @variable(model, x_SW_dst[sw_c], Bin)
    
    @variable(model, theta >= 0)

    # 1. Calcul des investissements (CAPEX)
    # MODIF 2 : Le budget paie pour les switchs source ET destination
    invest_R = sum(data.cost_bat_kW * x_bat_kW[i] + data.cost_bat_kWh * x_bat_kWh[i] for i in bat_c; init=0.0) +
               sum(data.cost_gen_kW * x_gen_kW[i] for i in gen_c; init=0.0) +
               sum(data.cost_switch * (x_SW_src[e] + x_SW_dst[e]) for e in sw_c; init=0.0) +
               sum(data.cost_harden_km * data.edges[e].length_km * x_H[e] for e in 1:E; init=0.0)

    # 2. Contraintes de Budgets et Capacités
    @constraint(model, sum(x_pv_kW[i] for i in pv_c; init=0.0) <= data.budget_PV)
    @constraint(model, [i = pv_c], x_pv_kW[i] <= data.nodes[i].max_pv_kW)
    @constraint(model, invest_R <= data.budget_R)

    # 3. Objectif SOTA : Uniquement la minimisation de la charge non desservie
    @objective(model, Min, theta)

    # MODIF 3 : Retourne les deux variables
    return model, x_bat_kW, x_bat_kWh, x_gen_kW, x_pv_kW, x_H, x_SW_src, x_SW_dst, theta
end

function run_benders(data::GridData, scenarios; max_iter=50, tol=1e-4)
    # MODIF 4 : Récupération des deux variables
    master, x_bat, x_batE, x_gen, x_pv, x_H, x_SW_src, x_SW_dst, theta = build_master_problem(data)
    K = length(scenarios)
    
    ids_bat = axes(x_bat, 1)
    ids_gen = axes(x_gen, 1)
    ids_pv  = axes(x_pv, 1)
    ids_sw  = axes(x_SW_src, 1)
    ids_H   = 1:length(data.edges)

    v_bat, v_batE, v_gen, v_SW_src, v_SW_dst, v_H = nothing, nothing, nothing, nothing, nothing, nothing
    current_theta = 0.0

    for iter in 1:max_iter
        optimize!(master)
        
        # Valeurs actuelles du Master
        v_bat    = Dict(i => value(x_bat[i])    for i in ids_bat)
        v_batE   = Dict(i => value(x_batE[i])   for i in ids_bat)
        v_gen    = Dict(i => value(x_gen[i])    for i in ids_gen)
        v_pv     = Dict(i => value(x_pv[i])     for i in ids_pv)
        v_H      = value.(x_H)
        
        # MODIF 5 : Extraction séparée
        v_SW_src = Dict(e => value(x_SW_src[e]) for e in ids_sw)
        v_SW_dst = Dict(e => value(x_SW_dst[e]) for e in ids_sw)

        total_obj = 0.0
        g_bat_kW  = Dict(i => 0.0 for i in ids_bat)
        g_bat_kWh = Dict(i => 0.0 for i in ids_bat)
        g_gen     = Dict(i => 0.0 for i in ids_gen)
        g_pv      = Dict(i => 0.0 for i in ids_pv)
        g_H       = zeros(length(ids_H))
        
        # MODIF 6 : Deux dictionnaires de gradients
        g_SW_src  = Dict(e => 0.0 for e in ids_sw)
        g_SW_dst  = Dict(e => 0.0 for e in ids_sw)

        for sc in scenarios
            # MODIF 7 : Envoi des deux dictionnaires au Sous-Problème
            res = solve_subproblem(data, sc, v_bat, v_batE, v_gen, v_pv, v_H, v_SW_src, v_SW_dst)
            
            total_obj += res.obj / K
            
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
                # MODIF 8 : Accumulation séparée des gradients
                g_SW_src[e] += res.d_SW_src[e] / K
                g_SW_dst[e] += res.d_SW_dst[e] / K
            end
        end

        current_theta = value(theta)
        println("Iter $iter : Master Theta = $(round(current_theta, digits=2)) | Recours Moyen = $(round(total_obj, digits=2))")

        # MODIF 9 : Coupe de Benders avec les deux termes Switch
        @constraint(master, theta >= total_obj + 
            sum(g_bat_kW[i]  * (x_bat[i]  - v_bat[i])  for i in ids_bat;  init=0.0) +
            sum(g_bat_kWh[i] * (x_batE[i] - v_batE[i]) for i in ids_bat;  init=0.0) +
            sum(g_gen[i]     * (x_gen[i]  - v_gen[i])  for i in ids_gen;  init=0.0) +
            sum(g_pv[i]      * (x_pv[i]   - v_pv[i])   for i in ids_pv;   init=0.0) +
            sum(g_H[e]       * (x_H[e]    - v_H[e])    for e in ids_H;    init=0.0) +
            sum(g_SW_src[e]  * (x_SW_src[e] - v_SW_src[e]) for e in ids_sw;   init=0.0) +
            sum(g_SW_dst[e]  * (x_SW_dst[e] - v_SW_dst[e]) for e in ids_sw;   init=0.0)
        )

        if abs(total_obj - current_theta) < tol
            println("✅ Convergence atteinte !")
            break
        end
    end

    # MODIF 10 : Retourne les deux plans d'investissements pour l'export I/O
    return (
        UB = current_theta, 
        x_R_bat = v_bat,
        x_R_gen = v_gen,
        x_SW_src = v_SW_src,
        x_SW_dst = v_SW_dst,
        x_H = v_H
    )
end