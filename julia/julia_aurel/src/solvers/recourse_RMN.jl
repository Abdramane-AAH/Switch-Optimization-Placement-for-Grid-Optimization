using JuMP, HiGHS

function in_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges) if data.edges[e].target == i]
end

function out_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges) if data.edges[e].source == i]
end

function all_incident_edges(i::Int, data::GridData)
    return [e for e in 1:length(data.edges)
            if data.edges[e].source == i || data.edges[e].target == i]
end

function solve_subproblem(data::GridData, sc, x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_v)
    # Remplacement de Gurobi par HiGHS
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    N = length(data.nodes)
    E = length(data.edges)

    sub_nodes = [i for i in 1:N if data.nodes[i].is_root]
    
    # Capacité maximale physique M (10 MW en kW, selon Table 8 du SOTA)
    M_CAP = 10000.0 

    # --- VARIABLES RELACHEES (Continuous Dispatch Validé) ---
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

    # Switch (RHS correct)
    @constraint(model, c_switch[e=1:E], -z[e] <= get(x_SW_v, e, 0.0) - 1.0)

    # Hardening (RHS correct)
    @constraint(model, c_harden[e=1:E], w[e] <= sc.edge_status[e] + x_H_v[e])
    
    @constraint(model, c_wz[e=1:E], w[e] <= z[e])
    @constraint(model, c_wsrc[e=1:E], w[e] <= y[data.edges[e].source])
    @constraint(model, c_wdst[e=1:E], w[e] <= y[data.edges[e].target])
    @constraint(model, c_dispatch[i=1:N], v[i] <= y[i] * sc.node_status[i])

    # --- CONTRAINTES DE GENERATION ---
    @constraint(model, [i=1:N], g_sub[i] <= 1e6 * (i in sub_nodes ? 1.0 : 0.0) * y[i])

    # 1. Le lien strict avec le Maître (Eq 15 : Pour extraire les bons Duals)
    @constraint(model, c_bat_kW[i=1:N],  g_bat[i] <= get(x_bat_v, i, 0.0))
    @constraint(model, c_bat_kWh[i=1:N], g_bat[i] <= get(x_batE_v, i, 0.0)) # Note: Simplification énergétique pour 1 pas de temps
    @constraint(model, c_gen[i=1:N],     g_gen[i] <= get(x_gen_v, i, 0.0))
    @constraint(model, c_pv[i=1:N],      g_pv[i]  <= get(x_pv_v, i, 0.0))

    # 2. Le lien strict avec la topologie locale (Eq 16 : Physique)
    # @constraint(model, [i=1:N], g_bat[i] <= M_CAP * y[i] * sc.node_status[i])
    # @constraint(model, [i=1:N], g_gen[i] <= M_CAP * y[i] * sc.node_status[i])
    # @constraint(model, [i=1:N], g_pv[i]  <= M_CAP * get(sc.pv_availability, i, 0.0) * y[i] * sc.node_status[i])

    @constraint(model, [i=1:N], g_pv[i]  <= M_CAP * y[i] * sc.node_status[i])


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
        return (obj=Inf, d_bat_kW=zeros(N), d_bat_kWh=zeros(N), d_gen=zeros(N), d_pv=zeros(N), d_H=zeros(E), d_SW=zeros(E))
    end

    # RETOUR STRICT AVEC LA BONNE NOMENCLATURE (d_gen et d_pv)
    return (
        obj       = objective_value(model),
        d_bat_kW  = dual.(c_bat_kW),
        d_bat_kWh = dual.(c_bat_kWh),
        d_gen     = dual.(c_gen),
        d_pv      = dual.(c_pv),
        d_H       = dual.(c_harden),
        d_SW      = dual.(c_switch)
    )
end