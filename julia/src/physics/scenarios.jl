"""
Common Random Numbers (CRN) scenario projection onto a contracted topology.
For each super-node, computes the surviving load fraction in [0, 1] so that
1-node zones preserve exact binary status while aggregated zones cap servable
demand to surviving physical nodes.
"""
function project_scenarios(
    raw_scenarios,
    zones::Vector{Vector{Int}},
    valid_edges_mask::Vector{Int}
)
    num_super_nodes = length(zones)
    reduced_scenarios = Vector{NamedTuple{(:node_status, :edge_status), Tuple{Vector{Float64}, Vector{Float64}}}}(
        undef, length(raw_scenarios)
    )

    for (k, raw_scen) in enumerate(raw_scenarios)
        n_status  = raw_scen.node_status
        e_status  = raw_scen.edge_status
        n_demands = hasproperty(raw_scen, :node_demands_kW) ? raw_scen.node_demands_kW : Float64[]
        has_demands = !isempty(n_demands)

        super_status = zeros(Float64, num_super_nodes)
        for (super_id, zone) in enumerate(zones)
            if length(zone) == 1
                super_status[super_id] = Float64(n_status[zone[1]])
            else
                total_d = has_demands ? sum(Float64(n_demands[node]) for node in zone) : 0.0
                if total_d > 0.0
                    surv_d = sum(Float64(n_demands[node]) * Float64(n_status[node]) for node in zone)
                    super_status[super_id] = clamp(surv_d / total_d, 0.0, 1.0)
                else
                    super_status[super_id] = sum(Float64(n_status[node]) for node in zone) / length(zone)
                end
            end
        end

        reduced_edge_status = isempty(valid_edges_mask) ? Float64[] : Float64.(e_status[valid_edges_mask])
        reduced_scenarios[k] = (node_status = super_status, edge_status = reduced_edge_status)
    end

    return reduced_scenarios
end