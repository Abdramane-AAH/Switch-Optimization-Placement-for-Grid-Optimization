"""
Common Random Numbers (CRN) scenario projection onto a contracted topology.
Computes surviving nodal load fractions in [0, 1] and tracks internal line
faults (`zone_fault = 0.0` when an unswitched internal line inside a super-node
fails), matching fault propagation physics (Eq. 10-11, Rossmann et al., 2026).
"""
function project_scenarios(
    raw_scenarios,
    zones::Vector{Vector{Int}},
    valid_edges_mask::Vector{Int};
    internal_edges_per_zone::Union{Nothing, Vector{Vector{Int}}} = nothing
)
    num_super_nodes = length(zones)
    reduced_scenarios = Vector{
        NamedTuple{(:node_status, :edge_status, :zone_fault), Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}
    }(undef, length(raw_scenarios))

    for (k, raw_scen) in enumerate(raw_scenarios)
        n_status  = raw_scen.node_status
        e_status  = raw_scen.edge_status
        n_demands = hasproperty(raw_scen, :node_demands_kW) ? raw_scen.node_demands_kW : Float64[]
        has_demands = !isempty(n_demands)

        super_status = zeros(Float64, num_super_nodes)
        zone_fault   = ones(Float64, num_super_nodes)

        for (super_id, zone) in enumerate(zones)
            if internal_edges_per_zone !== nothing
                for e_idx in internal_edges_per_zone[super_id]
                    if e_status[e_idx] < 0.5
                        zone_fault[super_id] = 0.0
                        break
                    end
                end
            end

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
        reduced_scenarios[k] = (
            node_status = super_status,
            edge_status = reduced_edge_status,
            zone_fault  = zone_fault
        )
    end

    return reduced_scenarios
end