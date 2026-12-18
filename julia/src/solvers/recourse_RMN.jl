"""
Second-stage LP-relaxed network-flow recourse model (E-CD-LP / RM_N)
using the open-source HiGHS solver.
Implements dual-end line switches (Eq. 7-11, 23-24) and exact Benders duals
following Rossmann, Luedtke & Roald (2026).
"""

in_edges(i::Int, data::GridData)  = [e for e in 1:length(data.edges) if data.edges[e].target == i]
out_edges(i::Int, data::GridData) = [e for e in 1:length(data.edges) if data.edges[e].source == i]

function solve_subproblem(
    data::GridData, sc,
    x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_src_v, x_SW_dst_v
)
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    N = length(data.nodes)
    E = length(data.edges)
    total_demand = sum(n.demand_kW for n in data.nodes; init = 0.0)
    M_CAP = max(1e4, 2.0 * total_demand)
    M_SUB = max(1e6, 10.0 * total_demand)

    # Relaxed second-stage variables
    @variable(model, 0.0 <= y[1:N] <= 1.0)
    @variable(model, 0.0 <= z_src[1:E] <= 1.0)
    @variable(model, 0.0 <= z_dst[1:E] <= 1.0)
    @variable(model, 0.0 <= w[1:E] <= 1.0)
    @variable(model, f[1:E])
    @variable(model, 0.0 <= v[1:N] <= 1.0)

    @variable(model, g_sub[1:N] >= 0.0)
    @variable(model, g_bat[1:N] >= 0.0)
    @variable(model, g_gen[1:N] >= 0.0)
    @variable(model, g_pv[1:N]  >= 0.0)

    # Objective (Eq. 1): weighted unmet load
    @objective(model, Min,
        sum(data.nodes[i].demand_kW * data.nodes[i].cost_Wi * (1.0 - v[i]) for i in 1:N; init = 0.0)
    )

    # First-stage switch coupling (Eq. 7): uninstalled switch stays closed (z >= 1 - x_SW)
    @constraint(model, c_switch_src[e=1:E], -z_src[e] <= get(x_SW_src_v, e, 0.0) - 1.0)
    @constraint(model, c_switch_dst[e=1:E], -z_dst[e] <= get(x_SW_dst_v, e, 0.0) - 1.0)

    # Line availability after hardening (Eq. 5, 23, 24): xi_L + (1 - xi_L) * x_H
    line_avail = [sc.edge_status[e] + (1.0 - sc.edge_status[e]) * x_H_v[e] for e in 1:E]

    @constraint(model, c_harden[e=1:E], w[e] <= line_avail[e])
    @constraint(model, c_propagate_src[e=1:E], y[data.edges[e].source] + z_src[e] <= 1.0 + line_avail[e])
    @constraint(model, c_propagate_dst[e=1:E], y[data.edges[e].target] + z_dst[e] <= 1.0 + line_avail[e])

    # Line energization & fault propagation across closed switches (Eq. 8-11)
    @constraint(model, c_wz_src[e=1:E], w[e] <= z_src[e])
    @constraint(model, c_wz_dst[e=1:E], w[e] <= z_dst[e])
    @constraint(model, c_wsrc[e=1:E],   w[e] <= y[data.edges[e].source])
    @constraint(model, c_wdst[e=1:E],   w[e] <= y[data.edges[e].target])
    @constraint(model, c_sync_1[e=1:E], -y[data.edges[e].source] + z_src[e] + z_dst[e] + y[data.edges[e].target] <= 2.0)
    @constraint(model, c_sync_2[e=1:E],  y[data.edges[e].source] + z_src[e] + z_dst[e] - y[data.edges[e].target] <= 2.0)

    # Dispatchable load serving (Eq. 32)
    @constraint(model, c_dispatch[i=1:N], v[i] <= y[i] * sc.node_status[i])

    # Generation capacity & outage coupling (Eq. 15-16)
    @constraint(model, [i=1:N], g_sub[i] <= M_SUB * (data.nodes[i].is_root ? 1.0 : 0.0) * y[i] * sc.node_status[i])

    @constraint(model, c_bat_kW[i=1:N],  g_bat[i] <= get(x_bat_v, i, 0.0))
    @constraint(model, c_bat_kWh[i=1:N], g_bat[i] <= get(x_batE_v, i, 0.0))
    @constraint(model, c_gen[i=1:N],     g_gen[i] <= get(x_gen_v, i, 0.0))
    @constraint(model, c_pv[i=1:N],      g_pv[i]  <= get(x_pv_v, i, 0.0))

    @constraint(model, [i=1:N], g_bat[i] <= M_CAP * y[i] * sc.node_status[i])
    @constraint(model, [i=1:N], g_gen[i] <= M_CAP * y[i] * sc.node_status[i])
    @constraint(model, [i=1:N], g_pv[i]  <= M_CAP * y[i] * sc.node_status[i])

    # Flow capacity & nodal power balance (Eq. 3-4)
    @constraint(model, c_fpos[e=1:E], f[e] <=  data.edges[e].capacity * w[e])
    @constraint(model, c_fneg[e=1:E], f[e] >= -data.edges[e].capacity * w[e])

    @constraint(model, flow_balance[i=1:N],
        sum(f[e] for e in in_edges(i, data);  init = 0.0) -
        sum(f[e] for e in out_edges(i, data); init = 0.0) +
        g_sub[i] + g_bat[i] + g_gen[i] + g_pv[i] >= data.nodes[i].demand_kW * v[i]
    )

    optimize!(model)

    if termination_status(model) != MOI.OPTIMAL
        @warn "Subproblem did not reach optimality: $(termination_status(model))"
        return (
            obj = Inf,
            d_bat_kW = zeros(N), d_bat_kWh = zeros(N),
            d_gen = zeros(N), d_pv = zeros(N),
            d_H = zeros(E), d_SW_src = zeros(E), d_SW_dst = zeros(E)
        )
    end

    # Complete dual subgradient for hardening across Eq. (5), (23), (24)
    d_H = E == 0 ? Float64[] : [
        (1.0 - sc.edge_status[e]) * (dual(c_harden[e]) + dual(c_propagate_src[e]) + dual(c_propagate_dst[e]))
        for e in 1:E
    ]

    return (
        obj       = objective_value(model),
        d_bat_kW  = N == 0 ? Float64[] : dual.(c_bat_kW),
        d_bat_kWh = N == 0 ? Float64[] : dual.(c_bat_kWh),
        d_gen     = N == 0 ? Float64[] : dual.(c_gen),
        d_pv      = N == 0 ? Float64[] : dual.(c_pv),
        d_H       = d_H,
        d_SW_src  = E == 0 ? Float64[] : dual.(c_switch_src),
        d_SW_dst  = E == 0 ? Float64[] : dual.(c_switch_dst)
    )
end