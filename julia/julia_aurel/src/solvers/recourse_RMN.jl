function solve_subproblem(data::GridData, sc, x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_src_v, x_SW_dst_v)
    # Remplacement de Gurobi par HiGHS
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    N = length(data.nodes)
    E = length(data.edges)
    sub_nodes = [i for i in 1:N if data.nodes[i].is_root]
    M_CAP = 10000.0 

    # --- VARIABLES RELACHEES ---
    @variable(model, 0.0 <= y[1:N] <= 1.0)
    
    # ETAPE A : Deux switchs par arête (un de chaque côté)
    @variable(model, 0.0 <= z_src[1:E] <= 1.0)
    @variable(model, 0.0 <= z_dst[1:E] <= 1.0)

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
    # (La fausse contrainte y[i] <= sc.node_status[i] a bien été supprimée)

    # ETAPE B : Les switchs sont bridés par les investissements du Maître (Éq 7)
    @constraint(model, c_switch_src[e=1:E], -z_src[e] <= get(x_SW_src_v, e, 0.0) - 1.0)
    @constraint(model, c_switch_dst[e=1:E], -z_dst[e] <= get(x_SW_dst_v, e, 0.0) - 1.0)

    # Hardening (Le flux est physiquement bloqué si câble cassé et non renforcé)
    @constraint(model, c_harden[e=1:E], w[e] <= sc.edge_status[e] + x_H_v[e])
    
    # ETAPE D : Propagation des pannes pour forcer l'ouverture des switchs (Éq 23 & 24)
    @constraint(model, c_propagate_src[e=1:E], 
        y[data.edges[e].source] + z_src[e] <= 1.0 + (sc.edge_status[e] + x_H_v[e]))
        
    @constraint(model, c_propagate_dst[e=1:E], 
        y[data.edges[e].target] + z_dst[e] <= 1.0 + (sc.edge_status[e] + x_H_v[e]))

    # ETAPE C : Le câble conduit (w=1) SEULEMENT SI les deux switchs sont fermés (Éq 8)
    @constraint(model, c_wz_src[e=1:E], w[e] <= z_src[e])
    @constraint(model, c_wz_dst[e=1:E], w[e] <= z_dst[e])

    @constraint(model, c_wsrc[e=1:E], w[e] <= y[data.edges[e].source])
    @constraint(model, c_wdst[e=1:E], w[e] <= y[data.edges[e].target])
    @constraint(model, c_dispatch[i=1:N], v[i] <= y[i] * sc.node_status[i])

    # --- CONTRAINTES DE GENERATION ---
    @constraint(model, [i=1:N], g_sub[i] <= 1e6 * (i in sub_nodes ? 1.0 : 0.0) * y[i])

    @constraint(model, c_bat_kW[i=1:N],  g_bat[i] <= get(x_bat_v, i, 0.0))
    @constraint(model, c_bat_kWh[i=1:N], g_bat[i] <= get(x_batE_v, i, 0.0)) 
    @constraint(model, c_gen[i=1:N],     g_gen[i] <= get(x_gen_v, i, 0.0))
    @constraint(model, c_pv[i=1:N],      g_pv[i]  <= get(x_pv_v, i, 0.0))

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
        return (obj=Inf, d_bat_kW=zeros(N), d_bat_kWh=zeros(N), d_gen=zeros(N), d_pv=zeros(N), d_H=zeros(E), d_SW_src=zeros(E), d_SW_dst=zeros(E))
    end

    # RETOUR STRICT AVEC LES DEUX DUALES POUR LES SWITCHS
    return (
        obj       = objective_value(model),
        d_bat_kW  = dual.(c_bat_kW),
        d_bat_kWh = dual.(c_bat_kWh),
        d_gen     = dual.(c_gen),
        d_pv      = dual.(c_pv),
        d_H       = dual.(c_harden),
        d_SW_src  = dual.(c_switch_src),
        d_SW_dst  = dual.(c_switch_dst)
    )
end