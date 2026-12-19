"""
First-stage investment master problem (IM_N) solved via Benders decomposition
using HiGHS with persistent warm-started second-stage LP subproblems.
Minimizes expected weighted load shed subject to resilience and PV investment
budgets (Eq. 30a-30i, Rossmann et al., 2026).
"""

function build_master_problem(data::GridData)
    model = Model(HiGHS.Optimizer)
    set_silent(model)

    N, E = length(data.nodes), length(data.edges)
    bat_c = [i for i in 1:N if data.nodes[i].has_bat_candidate]
    gen_c = [i for i in 1:N if data.nodes[i].has_gen_candidate]
    pv_c  = [i for i in 1:N if data.nodes[i].has_pv_candidate]
    sw_c  = [e for e in 1:E if data.edges[e].has_switch_candidate]

    @variable(model, x_bat_kW[bat_c]  >= 0.0)
    @variable(model, x_bat_kWh[bat_c] >= 0.0)
    @variable(model, x_gen_kW[gen_c]  >= 0.0)
    @variable(model, x_pv_kW[pv_c]    >= 0.0)
    @variable(model, x_H[1:E], Bin)
    @variable(model, x_SW_src[sw_c], Bin)
    @variable(model, x_SW_dst[sw_c], Bin)
    @variable(model, theta >= 0.0)

    invest_R = sum(data.cost_bat_kW * x_bat_kW[i] + data.cost_bat_kWh * x_bat_kWh[i] for i in bat_c; init = 0.0) +
               sum(data.cost_gen_kW * x_gen_kW[i] for i in gen_c; init = 0.0) +
               sum(data.cost_switch * (x_SW_src[e] + x_SW_dst[e]) for e in sw_c; init = 0.0) +
               sum(data.cost_harden_km * data.edges[e].length_km * x_H[e] for e in 1:E; init = 0.0)

    @constraint(model, sum(x_pv_kW[i] for i in pv_c; init = 0.0) <= data.budget_PV)
    @constraint(model, [i = pv_c], x_pv_kW[i] <= data.nodes[i].max_pv_kW)
    @constraint(model, invest_R <= data.budget_R)
    # Eliminate Benders dual degeneracy between identical single-period kW/kWh bounds
    @constraint(model, [i = bat_c], x_bat_kWh[i] == x_bat_kW[i])

    @objective(model, Min, theta)

    return model, x_bat_kW, x_bat_kWh, x_gen_kW, x_pv_kW, x_H, x_SW_src, x_SW_dst, theta
end

function run_benders(
    data::GridData,
    scenarios;
    max_iter::Int = 50,
    tol::Float64 = 1e-4,
    time_limit::Float64 = Inf,
    verbose::Bool = false
)
    t_start = time()
    master, x_bat, x_batE, x_gen, x_pv, x_H, x_SW_src, x_SW_dst, theta = build_master_problem(data)
    K = length(scenarios)
    K > 0 || error("scenarios must be non-empty")

    in_adj, out_adj = _build_adjacency(data)
    caches = [build_subproblem_cache(data, sc; in_adj = in_adj, out_adj = out_adj) for sc in scenarios]

    ids_bat = collect(axes(x_bat, 1))
    ids_gen = collect(axes(x_gen, 1))
    ids_pv  = collect(axes(x_pv, 1))
    ids_sw  = collect(axes(x_SW_src, 1))
    ids_H   = collect(1:length(data.edges))

    best_UB = Inf
    LB = 0.0
    converged = false
    iters = 0

    best_bat    = Dict{Int, Float64}(i => 0.0 for i in ids_bat)
    best_batE   = Dict{Int, Float64}(i => 0.0 for i in ids_bat)
    best_gen    = Dict{Int, Float64}(i => 0.0 for i in ids_gen)
    best_pv     = Dict{Int, Float64}(i => 0.0 for i in ids_pv)
    best_SW_src = Dict{Int, Float64}(e => 0.0 for e in ids_sw)
    best_SW_dst = Dict{Int, Float64}(e => 0.0 for e in ids_sw)
    best_H      = zeros(Float64, length(ids_H))

    for iter in 1:max_iter
        elapsed = time() - t_start
        if isfinite(time_limit)
            rem = time_limit - elapsed
            if rem <= 0.1
                verbose && println("Benders time limit reached ($(round(elapsed, digits=1))s).")
                break
            end
            set_optimizer_attribute(master, "time_limit", max(0.5, rem))
        end

        iters = iter
        optimize!(master)
        status = termination_status(master)
        if status != MOI.OPTIMAL && !has_values(master)
            @warn "Master problem status: $status"
            break
        end

        # Clamp MIP solver tolerances (prevents -1e-9 artificial subproblem infeasibility)
        v_bat    = Dict{Int, Float64}(i => max(0.0, value(x_bat[i]))  for i in ids_bat)
        v_batE   = Dict{Int, Float64}(i => max(0.0, value(x_batE[i])) for i in ids_bat)
        v_gen    = Dict{Int, Float64}(i => max(0.0, value(x_gen[i]))  for i in ids_gen)
        v_pv     = Dict{Int, Float64}(i => max(0.0, value(x_pv[i]))   for i in ids_pv)
        v_H      = isempty(ids_H) ? Float64[] : [round(clamp(value(x_H[e]), 0.0, 1.0)) for e in ids_H]
        v_SW_src = Dict{Int, Float64}(e => round(clamp(value(x_SW_src[e]), 0.0, 1.0)) for e in ids_sw)
        v_SW_dst = Dict{Int, Float64}(e => round(clamp(value(x_SW_dst[e]), 0.0, 1.0)) for e in ids_sw)

        total_obj = 0.0
        g_bat_kW  = Dict{Int, Float64}(i => 0.0 for i in ids_bat)
        g_bat_kWh = Dict{Int, Float64}(i => 0.0 for i in ids_bat)
        g_gen     = Dict{Int, Float64}(i => 0.0 for i in ids_gen)
        g_pv      = Dict{Int, Float64}(i => 0.0 for i in ids_pv)
        g_H       = zeros(Float64, length(ids_H))
        g_SW_src  = Dict{Int, Float64}(e => 0.0 for e in ids_sw)
        g_SW_dst  = Dict{Int, Float64}(e => 0.0 for e in ids_sw)

        sub_failed = false
        for cache in caches
            res = solve_subproblem!(cache, v_bat, v_batE, v_gen, v_pv, v_H, v_SW_src, v_SW_dst)
            if !isfinite(res.obj)
                sub_failed = true
                break
            end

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
                g_SW_src[e] += res.d_SW_src[e] / K
                g_SW_dst[e] += res.d_SW_dst[e] / K
            end
        end

        sub_failed && break

        if status == MOI.OPTIMAL
            LB = max(LB, value(theta))
        end

        if total_obj < best_UB
            best_UB     = total_obj
            best_bat    = v_bat
            best_batE   = v_batE
            best_gen    = v_gen
            best_pv     = v_pv
            best_SW_src = v_SW_src
            best_SW_dst = v_SW_dst
            best_H      = v_H
        end

        if verbose
            println("Iter $iter | LB = $(round(LB, digits=4)) | UB = $(round(best_UB, digits=4)) | Current = $(round(total_obj, digits=4))")
        end

        if (best_UB - LB) <= tol * max(1.0, abs(best_UB))
            converged = true
            verbose && println("Benders converged in $iter iterations.")
            break
        end

        @constraint(master, theta >= total_obj +
            sum(g_bat_kW[i]  * (x_bat[i]    - v_bat[i])    for i in ids_bat; init = 0.0) +
            sum(g_bat_kWh[i] * (x_batE[i]   - v_batE[i])   for i in ids_bat; init = 0.0) +
            sum(g_gen[i]     * (x_gen[i]    - v_gen[i])    for i in ids_gen; init = 0.0) +
            sum(g_pv[i]      * (x_pv[i]     - v_pv[i])     for i in ids_pv;  init = 0.0) +
            sum(g_H[e]       * (x_H[e]      - v_H[e])      for e in ids_H;   init = 0.0) +
            sum(g_SW_src[e]  * (x_SW_src[e] - v_SW_src[e]) for e in ids_sw;  init = 0.0) +
            sum(g_SW_dst[e]  * (x_SW_dst[e] - v_SW_dst[e]) for e in ids_sw;  init = 0.0)
        )

        if isfinite(time_limit) && (time() - t_start) >= time_limit
            break
        end
    end

    return (
        LB         = LB,
        UB         = best_UB,
        converged  = converged,
        iterations = iters,
        runtime_s  = time() - t_start,
        x_R_bat    = best_bat,
        x_R_batE   = best_batE,
        x_R_gen    = best_gen,
        x_R_pv     = best_pv,
        x_SW_src   = best_SW_src,
        x_SW_dst   = best_SW_dst,
        x_H        = best_H
    )
end