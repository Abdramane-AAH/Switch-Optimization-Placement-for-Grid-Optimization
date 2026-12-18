"""
Core data structures for the in-memory graph contraction and two-stage
stochastic optimization pipeline (Rossmann, Luedtke & Roald, 2026).
"""

struct SuperNode
    id::Int
    original_nodes::Vector{Int}
    is_root::Bool
    demand_kW::Float64
    cost_Wi::Float64
    has_bat_candidate::Bool
    has_gen_candidate::Bool
    has_pv_candidate::Bool
    max_pv_kW::Float64
end

struct ReducedEdge
    source::Int
    target::Int
    original_edge_id::Int
    length_km::Float64
    capacity::Float64
    has_switch_candidate::Bool
end

struct GridData
    nodes::Vector{SuperNode}
    edges::Vector{ReducedEdge}
    budget_R::Float64
    budget_PV::Float64
    cost_bat_kW::Float64
    cost_bat_kWh::Float64
    cost_gen_kW::Float64
    cost_switch::Float64
    cost_harden_km::Float64
end

"""
Construct `GridData` from topology using default cost parameters aligned with
Rossmann et al. (2026), Table 7.
"""
function GridData(
    nodes::Vector{SuperNode},
    edges::Vector{ReducedEdge};
    budget_R::Float64 = 1_000_000.0,
    budget_PV::Float64 = 250_000.0,
    cost_bat_kW::Float64 = 371.0,
    cost_bat_kWh::Float64 = 185.0,
    cost_gen_kW::Float64 = 2240.0,
    cost_switch::Float64 = 50_000.0,
    cost_harden_km::Float64 = 1_000_000.0
)
    return GridData(
        nodes, edges,
        budget_R, budget_PV,
        cost_bat_kW, cost_bat_kWh, cost_gen_kW,
        cost_switch, cost_harden_km
    )
end

struct RawScenario
    node_status::Vector{Float64}     # 1.0 = active, 0.0 = outaged
    edge_status::Vector{Float64}     # 1.0 = active, 0.0 = outaged
    node_demands_kW::Vector{Float64}
end

# Schema-resilient column lookup (supports both `has_*` and `is_*` conventions)
function _col(df::DataFrame, primary::Symbol, fallback::Symbol)
    if hasproperty(df, primary)
        return df[!, primary]
    elseif hasproperty(df, fallback)
        return df[!, fallback]
    else
        error("DataFrame is missing required column :$primary (or fallback :$fallback)")
    end
end

function _node_row_map(nodes_df::DataFrame)
    ids = _col(nodes_df, :node_id, :id)
    return Dict{Int, Int}(Int(id) => idx for (idx, id) in enumerate(ids))
end