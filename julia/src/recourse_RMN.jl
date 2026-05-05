# recourse_RMN.jl
using JuMP, Gurobi

function in_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges) if data.edges[e].dst == i]
end

function out_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges) if data.edges[e].src == i]
end

function all_incident_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges)
            if data.edges[e].src == i || data.edges[e].dst == i]
end

function generate_scenarios(data::GridData, K::Int)
    scenarios    = []
    attempts     = 0
    max_attempts = K * 20

    while length(scenarios) < K && attempts < max_attempts
        attempts += 1
        edge_status = [rand() > data.edges[e].prob_failure ? 1.0 : 0.0
                       for e in 1:length(data.edges)]
        node_status = [rand() > data.nodes[i].prob_failure ? 1.0 : 0.0
                       for i in 1:length(data.nodes)]
        if all(edge_status .== 1.0) && all(node_status .== 1.0)
            continue
        end
        push!(scenarios, (edge_status=edge_status, node_status=node_status))
    end
    return scenarios
end

function solve_subproblem(data::GridData, scenario,
                          x_R_bat_val, x_R_gen_val,
                          x_H_val, x_SW_val,
                          bat_candidates, gen_candidates;
                          debug::Bool=false)
    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    N = length(data.nodes)
    E = length(data.edges)

    # Identifie les noeuds substation (prob_failure=0 et demande=0)
    sub_nodes = [i for i in 1:N
                 if data.nodes[i].prob_failure == 0.0 &&
                    data.nodes[i].demand_kW    == 0.0]

    # --- VARIABLES RELACHEES (LP pour Benders) ---
    @variable(model, 0.0 <= y[1:N] <= 1.0)
    @variable(model, 0.0 <= z[1:E] <= 1.0)
    @variable(model, 0.0 <= w[1:E] <= 1.0)
    @variable(model, f[1:E])
    @variable(model, 0.0 <= v[1:N] <= 1.0)

    # Injection substation (éq. 16 du papier, ressource Sub)
    # Capacité illimitée (1e6) mais seulement si le noeud est actif
    @variable(model, g_sub[1:N] >= 0.0)

    # Batteries et générateurs (capacités fixes passées en paramètre)
    @variable(model, g_bat[1:N] >= 0.0)
    @variable(model, g_gen[1:N] >= 0.0)

    # --- FONCTION OBJECTIF (éq. 1 du papier) ---
    @objective(model, Min,
        sum(data.nodes[i].demand_kW * data.nodes[i].cost_Wi * (1.0 - v[i])
            for i in 1:N))

    # --- CONTRAINTES TOPOLOGIQUES ---

    # État des noeuds (éq. 6/32)
    @constraint(model, node_status_con[i=1:N],
        y[i] <= scenario.node_status[i])

    # Hardening (éq. 5) — dual = sensibilité par rapport à x_H
    @constraint(model, c_hardening[e=1:E],
        w[e] <= scenario.edge_status[e] + x_H_val[e])

    # Switch (éq. 7) — dual = sensibilité par rapport à x_SW
    @constraint(model, c_switch[e=1:E],
        z[e] <= x_SW_val[e] + (data.edges[e].is_always_closed ? 1.0 : 0.0))

    # w limité par z (éq. 8)
    @constraint(model, c_wz[e=1:E], w[e] <= z[e])

    # w limité par les noeuds aux deux extrémités (éq. 9)
    @constraint(model, c_wsrc[e=1:E], w[e] <= y[data.edges[e].src])
    @constraint(model, c_wdst[e=1:E], w[e] <= y[data.edges[e].dst])

    # Dispatch continu (éq. 32)
    @constraint(model, c_dispatch[i=1:N],
        v[i] <= y[i] * scenario.node_status[i])

    # --- CONTRAINTES DE GENERATION (éq. 15, 16 du papier) ---

    # Substation : injection illimitée seulement sur les noeuds substation
    # et seulement si le noeud est actif (éq. 16 avec capacité très grande)
    @constraint(model, [i=1:N],
        g_sub[i] <= 1e6 * (i in sub_nodes ? 1.0 : 0.0) * y[i])

    # Batterie : limitée par la capacité installée x_R_bat (éq. 15)
    @constraint(model, c_bat[i=1:N],
        g_bat[i] <= (i in bat_candidates ? x_R_bat_val[i] : 0.0) *
                    scenario.node_status[i] * y[i])

    # Générateur : limité par la capacité installée x_R_gen (éq. 15)
    @constraint(model, c_gen[i=1:N],
        g_gen[i] <= (i in gen_candidates ? x_R_gen_val[i] : 0.0) *
                    scenario.node_status[i] * y[i])

    # --- CONTRAINTES DE FLUX (éq. 3, 4) ---

    # Capacité bidirectionnelle
    @constraint(model, c_fpos[e=1:E],
        f[e] <=  data.edges[e].capacity * w[e])
    @constraint(model, c_fneg[e=1:E],
        f[e] >= -data.edges[e].capacity * w[e])

    # Équilibre nodal (éq. 3 du papier)
    # x_R dans le RHS pour avoir les bons duals pour Benders
    @constraint(model, flow_balance[i=1:N],
        sum(f[e] for e in in_edges(i, data)) -
        sum(f[e] for e in out_edges(i, data)) +
        g_sub[i] + g_bat[i] + g_gen[i]
        >= data.nodes[i].demand_kW * v[i])

    optimize!(model)

    if termination_status(model) != MOI.OPTIMAL
        @warn "Sous-problème non optimal : $(termination_status(model))"
        return Inf, zeros(N), zeros(E), zeros(E)
    end

    obj = objective_value(model)

    # Duals pour les coupes de Benders
    # On prend les duals de c_bat et c_gen car x_R apparaît dans ces contraintes
    duals_bat = dual.(c_bat)   # sensibilité sur x_R_bat
    duals_gen = dual.(c_gen)   # sensibilité sur x_R_gen
    duals_H   = dual.(c_hardening)
    duals_SW  = dual.(c_switch)

    # Construit un vecteur de duals par noeud pour x_R
    # (combinaison des duals batterie et générateur)
    duals_R = duals_bat .+ duals_gen

    if debug
        @info "--- DEBUG solve_subproblem ---"
        @info "scenario.edge_status = $(scenario.edge_status)"
        @info "scenario.node_status = $(scenario.node_status)"
        @info "sub_nodes            = $sub_nodes"
        @info "x_H_val              = $x_H_val"
        @info "x_SW_val             = $x_SW_val"
        @info "w values             = $(value.(w))"
        @info "z values             = $(value.(z))"
        @info "y values             = $(value.(y))"
        @info "v values             = $(value.(v))"
        @info "g_sub values         = $(value.(g_sub))"
        @info "g_bat values         = $(value.(g_bat))"
        @info "g_gen values         = $(value.(g_gen))"
        @info "dual c_bat           = $duals_bat"
        @info "dual c_gen           = $duals_gen"
        @info "dual c_hardening     = $duals_H"
        @info "dual c_switch        = $duals_SW"
        @info "--- FIN DEBUG ---"
    end

    return obj, duals_R, duals_H, duals_SW
end