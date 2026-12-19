"""
Second-stage LP-relaxed network-flow recourse model (E-CD-LP / RM_N)
using the open-source HiGHS solver with persistent warm-started LP models.
Implements dual-end line switches (Eq. 7-11, 23-24) and exact Benders duals
following Rossmann, Luedtke & Roald (2026).
"""

in_edges(i::Int, data::GridData)  = [e for e in 1:length(data.edges) if data.edges[e].target == i]
out_edges(i::Int, data::GridData) = [e for e in 1:length(data.edges) if data.edges[e].source == i]

struct SubproblemCache
    model::Model
    edge_status::Vector{Float64}
    c_switch_src::Vector{ConstraintRef}
    c_switch_dst::Vector{ConstraintRef}
    c_harden::Vector{ConstraintRef}
    c_propagate_src::Vector{ConstraintRef}
    c_propagate_dst::Vector{ConstraintRef}
    c_bat_kW::Vector{ConstraintRef}
    c_bat_kWh::Vector{ConstraintRef}
    c_gen::Vector{ConstraintRef}
    c_pv::Vector{ConstraintRef}
end

function _build_adjacency(data::GridData)
    N = length(data.nodes)
    in_adj  = [Int[] for _ in 1:N]
    out_adj = [Int[] for _ in 1:N]
    for (e, edge) in enumerate(data.edges)
        push!(out_adj[edge.source], e)
        push!(in_adj[edge.target], e)
    end
    return in_adj, out_adj
end

function build_subproblem_cache(
    data::GridData,
    sc;
    in_adj::Union{Nothing, Vector{Vector{Int}}} = nothing,
    out_adj::Union{Nothing, Vector{Vector{Int}}} = nothing
)
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    N = length(data.nodes)
    E = length(data.edges)
    if in_adj === nothing || out_adj === nothing
        in_adj, out_adj = _build_adjacency(data)
    end

    total_demand = sum(n.demand_kW for n in data.nodes; init = 0.0)
    M_CAP = max(1e4, 2.0 * total_demand)
    M_SUB = max(1e6, 10.0 * total_demand)
    e_status = Float64.(sc.edge_status)
    n_status = Float64.(sc.node_status)
    z_fault  = hasproperty(sc, :zone_fault) ? Float64.(sc.zone_fault) : ones(Float64, N)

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

    @objective(model, Min,
        sum(data.nodes[i].demand_kW * data.nodes[i].cost_Wi * (1.0 - v[i]) for i in 1:N; init = 0.0)
    )

    c_switch_src    = Vector{ConstraintRef}(undef, E)
    c_switch_dst    = Vector{ConstraintRef}(undef, E)
    c_harden        = Vector{ConstraintRef}(undef, E)
    c_propagate_src = Vector{ConstraintRef}(undef, E)
    c_propagate_dst = Vector{ConstraintRef}(undef, E)

    for e in 1:E
        src = data.edges[e].source
        dst = data.edges[e].target
        es  = e_status[e]

        c_switch_src[e]    = @constraint(model, -z_src[e] <= -1.0)
        c_switch_dst[e]    = @constraint(model, -z_dst[e] <= -1.0)
        c_harden[e]        = @constraint(model, w[e] <= es)
        c_propagate_src[e] = @constraint(model, y[src] + z_src[e] <= 1.0 + es)
        c_propagate_dst[e] = @constraint(model, y[dst] + z_dst[e] <= 1.0 + es)

        @constraint(model, w[e] <= z_src[e])
        @constraint(model, w[e] <= z_dst[e])
        @constraint(model, w[e] <= y[src])
        @constraint(model, w[e] <= y[dst])
        @constraint(model, -y[src] + z_src[e] + z_dst[e] + y[dst] <= 2.0)
        @constraint(model,  y[src] + z_src[e] + z_dst[e] - y[dst] <= 2.0)
        @constraint(model, f[e] <=  data.edges[e].capacity * w[e])
        @constraint(model, f[e] >= -data.edges[e].capacity * w[e])
    end

    c_bat_kW  = Vector{ConstraintRef}(undef, N)
    c_bat_kWh = Vector{ConstraintRef}(undef, N)
    c_gen     = Vector{ConstraintRef}(undef, N)
    c_pv      = Vector{ConstraintRef}(undef, N)

    for i in 1:N
        ns = n_status[i]
        # Unisolated internal line fault de-energizes the super-node and propagates via Eq. 10-11
        if z_fault[i] < 0.5
            @constraint(model, y[i] <= 0.0)
        end

        @constraint(model, v[i] <= y[i] * ns)
        @constraint(model, g_sub[i] <= M_SUB * (data.nodes[i].is_root ? 1.0 : 0.0) * y[i] * ns)

        c_bat_kW[i]  = @constraint(model, g_bat[i] <= 0.0)
        c_bat_kWh[i] = @constraint(model, g_bat[i] <= 0.0)
        c_gen[i]     = @constraint(model, g_gen[i] <= 0.0)
        c_pv[i]      = @constraint(model, g_pv[i]  <= 0.0)

        @constraint(model, g_bat[i] <= M_CAP * y[i] * ns)
        @constraint(model, g_gen[i] <= M_CAP * y[i] * ns)
        @constraint(model, g_pv[i]  <= M_CAP * y[i] * ns)

        @constraint(model,
            sum(f[e] for e in in_adj[i];  init = 0.0) -
            sum(f[e] for e in out_adj[i]; init = 0.0) +
            g_sub[i] + g_bat[i] + g_gen[i] + g_pv[i] >= data.nodes[i].demand_kW * v[i]
        )
    end

    return SubproblemCache(
        model, e_status,
        c_switch_src, c_switch_dst, c_harden, c_propagate_src, c_propagate_dst,
        c_bat_kW, c_bat_kWh, c_gen, c_pv
    )
end

function solve_subproblem!(
    cache::SubproblemCache,
    x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_src_v, x_SW_dst_v
)
    N = length(cache.c_bat_kW)
    E = length(cache.c_harden)

    for e in 1:E
        sw_s = clamp(Float64(get(x_SW_src_v, e, 0.0)), 0.0, 1.0)
        sw_d = clamp(Float64(get(x_SW_dst_v, e, 0.0)), 0.0, 1.0)
        xh   = clamp(Float64(x_H_v[e]), 0.0, 1.0)

        set_normalized_rhs(cache.c_switch_src[e], sw_s - 1.0)
        set_normalized_rhs(cache.c_switch_dst[e], sw_d - 1.0)
        es = cache.edge_status[e]
        line_avail = es + (1.0 - es) * xh
        set_normalized_rhs(cache.c_harden[e], line_avail)
        set_normalized_rhs(cache.c_propagate_src[e], 1.0 + line_avail)
        set_normalized_rhs(cache.c_propagate_dst[e], 1.0 + line_avail)
    end

    for i in 1:N
        set_normalized_rhs(cache.c_bat_kW[i],  max(0.0, Float64(get(x_bat_v,  i, 0.0))))
        set_normalized_rhs(cache.c_bat_kWh[i], max(0.0, Float64(get(x_batE_v, i, 0.0))))
        set_normalized_rhs(cache.c_gen[i],     max(0.0, Float64(get(x_gen_v,  i, 0.0))))
        set_normalized_rhs(cache.c_pv[i],      max(0.0, Float64(get(x_pv_v,   i, 0.0))))
    end

    optimize!(cache.model)

    if termination_status(cache.model) != MOI.OPTIMAL
        @warn "Subproblem did not reach optimality: $(termination_status(cache.model))"
        return (
            obj = Inf,
            d_bat_kW = zeros(N), d_bat_kWh = zeros(N),
            d_gen = zeros(N), d_pv = zeros(N),
            d_H = zeros(E), d_SW_src = zeros(E), d_SW_dst = zeros(E)
        )
    end

    d_H = E == 0 ? Float64[] : [
        (1.0 - cache.edge_status[e]) * (dual(cache.c_harden[e]) + dual(cache.c_propagate_src[e]) + dual(cache.c_propagate_dst[e]))
        for e in 1:E
    ]

    return (
        obj       = objective_value(cache.model),
        d_bat_kW  = N == 0 ? Float64[] : dual.(cache.c_bat_kW),
        d_bat_kWh = N == 0 ? Float64[] : dual.(cache.c_bat_kWh),
        d_gen     = N == 0 ? Float64[] : dual.(cache.c_gen),
        d_pv      = N == 0 ? Float64[] : dual.(cache.c_pv),
        d_H       = d_H,
        d_SW_src  = E == 0 ? Float64[] : dual.(cache.c_switch_src),
        d_SW_dst  = E == 0 ? Float64[] : dual.(cache.c_switch_dst)
    )
end

function solve_subproblem(
    data::GridData, sc,
    x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_src_v, x_SW_dst_v
)
    cache = build_subproblem_cache(data, sc)
    return solve_subproblem!(cache, x_bat_v, x_batE_v, x_gen_v, x_pv_v, x_H_v, x_SW_src_v, x_SW_dst_v)
end

"""
Evaluate any fixed physical first-stage investment plan directly on the full
unreduced network recourse model (RM_N) across all scenarios.
"""
function evaluate_physical_solution(data::GridData, scenarios, sol)
    K = length(scenarios)
    K > 0 || error("scenarios must be non-empty")
    in_adj, out_adj = _build_adjacency(data)

    x_bat  = hasproperty(sol, :x_R_bat)  ? sol.x_R_bat  : Dict{Int, Float64}()
    x_batE = hasproperty(sol, :x_R_batE) ? sol.x_R_batE : Dict{Int, Float64}()
    x_gen  = hasproperty(sol, :x_R_gen)  ? sol.x_R_gen  : Dict{Int, Float64}()
    x_pv   = hasproperty(sol, :x_R_pv)   ? sol.x_R_pv   : Dict{Int, Float64}()
    x_H    = hasproperty(sol, :x_H)      ? sol.x_H      : zeros(Float64, length(data.edges))
    x_SWs  = hasproperty(sol, :x_SW_src) ? sol.x_SW_src : Dict{Int, Float64}()
    x_SWd  = hasproperty(sol, :x_SW_dst) ? sol.x_SW_dst : Dict{Int, Float64}()

    total_obj = 0.0
    for sc in scenarios
        cache = build_subproblem_cache(data, sc; in_adj = in_adj, out_adj = out_adj)
        res = solve_subproblem!(cache, x_bat, x_batE, x_gen, x_pv, x_H, x_SWs, x_SWd)
        isfinite(res.obj) || return Inf
        total_obj += res.obj / K
    end
    return total_obj
end