# model_IMN.jl
using JuMP, Gurobi

function build_master_problem(data::GridData)
    model = Model(() -> Gurobi.Optimizer(GRB_ENV))
    
    set_optimizer_attribute(model, "OutputFlag", 0)

    N = length(data.nodes)
    E = length(data.edges)

    bat_candidates = [i for i in 1:N if data.nodes[i].has_bat_candidate]
    gen_candidates = [i for i in 1:N if data.nodes[i].has_gen_candidate]

    # --- VARIABLES DE PREMIER STADE ---
    @variable(model, x_R_bat[bat_candidates] >= 0)
    @variable(model, x_R_gen[gen_candidates] >= 0)

    # Relaxées en continu [0,1] pour compatibilité Benders
    @variable(model, 0.0 <= x_H[1:E]  <= 1.0)
    @variable(model, 0.0 <= x_SW[1:E] <= 1.0)

    @variable(model, theta >= 0)

    # --- FONCTION OBJECTIF (éq. 30a) ---
    @objective(model, Min, theta)

    # --- CONTRAINTES DE BUDGET (éq. 30b) ---
    @constraint(model, budget_resources,
        sum(data.cost_unit_R[i] * x_R_bat[i] for i in bat_candidates; init=0.0) +
        sum(data.cost_unit_R[i] * x_R_gen[i] for i in gen_candidates; init=0.0)
        <= data.budget_R)

    @constraint(model, budget_infra,
        sum(data.cost_unit_H[e]  * x_H[e]  for e in 1:E; init=0.0) +
        sum(data.cost_unit_SW[e] * x_SW[e] for e in 1:E; init=0.0)
        <= data.budget_H + data.budget_SW)

    return model, x_R_bat, x_R_gen, x_H, x_SW, theta, bat_candidates, gen_candidates
end


function run_benders(data::GridData, K::Int;
                     max_iter::Int=100, tol::Float64=1e-4)

    scenarios = generate_scenarios(data, K)
    K_eff     = length(scenarios)
    @info "Scénarios générés : $K_eff (demandés : $K)"

    if K_eff == 0
        @error "Aucun scénario généré, vérifier les prob_failure"
        return (x_R_bat=Dict{Int,Float64}(), x_R_gen=Dict{Int,Float64}(),
                x_H=Float64[], x_SW=Float64[], LB=-Inf, UB=Inf)
    end

    master, x_R_bat, x_R_gen, x_H, x_SW, theta, bat_cands, gen_cands =
        build_master_problem(data)

    N  = length(data.nodes)
    E  = length(data.edges)
    LB = -Inf
    UB = +Inf

    for iter in 1:max_iter

        # ── ETAPE 1 : Résoudre le master ──────────────────────────────────
        optimize!(master)

        if termination_status(master) != MOI.OPTIMAL
            @error "Master non optimal à l'itération $iter"
            break
        end

        LB          = objective_value(master)
        x_R_bat_val = Dict(i => value(x_R_bat[i]) for i in bat_cands)
        x_R_gen_val = Dict(i => value(x_R_gen[i]) for i in gen_cands)
        x_H_val     = [value(x_H[e]) for e in 1:E]
        x_SW_val    = [value(x_SW[e]) for e in 1:E]
        theta_val   = value(theta)

        # ── ETAPE 2 : Sous-problèmes + coupe agrégée ──────────────────────
        total_obj = 0.0
        agg_obj   = 0.0
        agg_R     = zeros(N)   # gradient agrégé sur x_R (bat + gen)
        agg_H     = zeros(E)   # gradient agrégé sur x_H
        agg_SW    = zeros(E)   # gradient agrégé sur x_SW

        for (k, scenario) in enumerate(scenarios)

            obj_k, duals_R, duals_H, duals_SW = solve_subproblem(
                data, scenario,
                x_R_bat_val, x_R_gen_val,
                x_H_val, x_SW_val,
                bat_cands, gen_cands;
                debug = (iter == 1 && k == 1)
            )

            if obj_k == Inf
                @warn "Scénario $k infaisable, ignoré"
                continue
            end

            total_obj += obj_k / K_eff

            # Accumule les gradients pondérés par 1/K_eff
            agg_obj += obj_k  / K_eff
            agg_R   += duals_R / K_eff
            agg_H   += duals_H / K_eff
            agg_SW  += duals_SW / K_eff
        end

        UB = min(UB, total_obj)

        # ── COUPE AGREGEE DE BENDERS ───────────────────────────────────────
        # Une seule coupe par itération sur l'espérance des gradients
        if theta_val < agg_obj - tol
            @constraint(master,
                theta >= agg_obj

                    # Gradient sur batteries
                    + sum(agg_R[i] * (x_R_bat[i] - x_R_bat_val[i])
                          for i in bat_cands; init=0.0)

                    # Gradient sur générateurs
                    + sum(agg_R[i] * (x_R_gen[i] - x_R_gen_val[i])
                          for i in gen_cands; init=0.0)

                    # Gradient sur hardening
                    + sum(agg_H[e] * (x_H[e] - x_H_val[e])
                          for e in 1:E; init=0.0)

                    # Gradient sur switches
                    + sum(agg_SW[e] * (x_SW[e] - x_SW_val[e])
                          for e in 1:E; init=0.0)
            )
        end

        @info "Iter $iter | LB = $(round(LB, digits=4)) | " *
              "UB = $(round(UB, digits=4)) | " *
              "Gap = $(round((UB-LB)/max(1.0,abs(UB))*100, digits=2))%"

        # ── CONVERGENCE ────────────────────────────────────────────────────
        if UB - LB <= tol * max(1.0, abs(UB))
            @info "Convergence atteinte à l'itération $iter"
            break
        end
    end

    # --- SOLUTION FINALE ---
    # On résout le master une dernière fois pour avoir un statut valide
    optimize!(master)

    if termination_status(master) != MOI.OPTIMAL
        @warn "Pas de solution optimale disponible en fin de boucle"
        return (x_R_bat=Dict{Int,Float64}(), x_R_gen=Dict{Int,Float64}(),
                x_H=zeros(E), x_SW=zeros(E),
                LB=LB, UB=UB)
    end

    return (
        x_R_bat = Dict(i => value(x_R_bat[i]) for i in bat_cands),
        x_R_gen = Dict(i => value(x_R_gen[i]) for i in gen_cands),
        x_H     = [value(x_H[e]) for e in 1:E],
        x_SW    = [value(x_SW[e]) for e in 1:E],
        LB      = LB,
        UB      = UB
    )
end