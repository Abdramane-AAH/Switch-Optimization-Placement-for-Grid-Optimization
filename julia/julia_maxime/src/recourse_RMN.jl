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

function solve_subproblem(data::GridData, sc, x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_v)
    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    N = length(data.nodes)
    E = length(data.edges)

    sub_nodes = [i for i in 1:N if data.nodes[i].is_root]

    # --- VARIABLES RELACHEES ---
    @variable(model, 0.0 <= y[1:N] <= 1.0)
    @variable(model, 0.0 <= z[1:E] <= 1.0)
    @variable(model, 0.0 <= w[1:E] <= 1.0)
    @variable(model, f[1:E])
    @variable(model, 0.0 <= v[1:N] <= 1.0)

    @variable(model, g_sub[1:N] >= 0.0)
    @variable(model, g_bat[1:N] >= 0.0)
    @variable(model, g_gen[1:N] >= 0.0)
    @variable(model, g_pv[1:N] >= 0.0)

    # --- OBJECTIF ---
    @objective(model, Min, sum(data.nodes[i].demand_kW * data.nodes[i].cost_Wi * (1.0 - v[i]) for i in 1:N))

    # --- CONTRAINTES TOPOLOGIQUES ---
    @constraint(model, node_status_con[i=1:N], y[i] <= sc.node_status[i])

    # Switch: Si pas de switch (x_SW=0), la ligne reste fermée (z >= 1 -> -z <= -1)
    @constraint(model, c_switch[e=1:E], -z[e] <= get(x_SW_v, e, 0.0) - 1.0)

    # Hardening
    @constraint(model, c_harden[e=1:E], w[e] <= sc.edge_status[e] + x_H_v[e])
    
    @constraint(model, c_wz[e=1:E], w[e] <= z[e])
    @constraint(model, c_wsrc[e=1:E], w[e] <= y[data.edges[e].src])
    @constraint(model, c_wdst[e=1:E], w[e] <= y[data.edges[e].dst])
    @constraint(model, c_dispatch[i=1:N], v[i] <= y[i] * sc.node_status[i])

    # --- CONTRAINTES DE GENERATION ---
    @constraint(model, [i=1:N], g_sub[i] <= 1e6 * (i in sub_nodes ? 1.0 : 0.0) * y[i])

    @constraint(model, c_bat_kW[i=1:N],  g_bat[i] <= get(x_bat_v, i, 0.0) * y[i])
    @constraint(model, c_bat_kWh[i=1:N], g_bat[i] <= get(x_batE_v, i, 0.0) * y[i])
    @constraint(model, c_gen[i=1:N],     g_gen[i] <= get(x_gen_v, i, 0.0) * y[i])
    
    # Solaire (nécessite que le scénario fournisse pv_availability, ex: facteur de capacité 0.0 à 1.0)
    @constraint(model, c_pv[i=1:N],      g_pv[i] <= get(x_pv_v, i, 0.0) * get(sc.pv_availability, i, 0.0) * y[i])

    # --- CONTRAINTES DE FLUX ---
    @constraint(model, c_fpos[e=1:E], f[e] <=  data.edges[e].capacity * w[e])
    @constraint(model, c_fneg[e=1:E], f[e] >= -data.edges[e].capacity * w[e])

    @constraint(model, flow_balance[i=1:N], 
        sum(f[e] for e in in_edges(i, data)) - 
        sum(f[e] for e in out_edges(i, data)) + 
        g_sub[i] + g_bat[i] + g_gen[i] + g_pv[i] >= data.nodes[i].demand_kW * v[i])

    optimize!(model)

    if termination_status(model) != MOI.OPTIMAL
        @warn "Sous-problème non optimal : $(termination_status(model))"
        return (obj=Inf, d_bat_kW=zeros(N), d_bat_kWh=zeros(N), d_gen_kW=zeros(N), d_pv_kW=zeros(N), d_H=zeros(E), d_SW=zeros(E))
    end

    # RETOUR STRICT DE TOUTES LES VARIABLES DUALES SEPAREES
    return (
        obj       = objective_value(model),
        d_bat_kW  = dual.(c_bat_kW),
        d_bat_kWh = dual.(c_bat_kWh),
        d_gen_kW  = dual.(c_gen),
        d_pv_kW   = dual.(c_pv),
        d_H       = dual.(c_harden),
        d_SW      = dual.(c_switch)
    )
end