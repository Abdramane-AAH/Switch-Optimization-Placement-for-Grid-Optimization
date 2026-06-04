# test/runtests.jl
using Test
using JSON3
using JuMP
using Gurobi
const GRB_ENV = Gurobi.Env()
import Logging

Logging.disable_logging(Logging.Info)

include(joinpath(@__DIR__, "..", "src", "loader.jl"))
include(joinpath(@__DIR__, "..", "src", "recourse_RMN.jl"))
include(joinpath(@__DIR__, "..", "src", "model_IMN.jl"))

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

function make_test_grid(;
    demand::Float64   = 100.0,
    capacity::Float64 = 500.0,
    budget_R::Float64  = 1e6,
    budget_PV::Float64 = 5e5
)
    nodes = [
        # Substation : racine, prob_failure=0, pas de ressource
        SuperNode(1, true,  0.0,    0.0, 0.0,  false, false, false, 0.0),
        # Candidat batterie + PV
        SuperNode(2, false, demand, 1.0, 0.05, true,  false, true,  50.0),
        # Candidat générateur
        SuperNode(3, false, demand, 1.0, 0.05, false, true,  false, 0.0),
        # Consommateur pur
        SuperNode(4, false, demand, 1.0, 0.05, false, false, false, 0.0),
    ]

    edges = [
        # Substation→2 : 5km, pas de switch (toujours fermé), jamais en panne
        ReducedEdge(1, 2, 5.0,  capacity, 0.0,  false),
        # Arêtes normales avec candidats switch
        ReducedEdge(2, 3, 10.0, capacity, 0.05, true),
        ReducedEdge(3, 4, 2.0,  capacity, 0.05, true),
    ]

    return GridData(nodes, edges,
                    budget_R, budget_PV,
                    371.0, 500.0, 200.0, 50_000.0, 1_000_000.0)
end

function make_test_json(tmpdir::String)
    json_str = """
    {
      "budget_R": 1000000.0,
      "budget_PV": 500000.0,
      "nodes": [
        {"id":1, "is_root":true, "demand_kW":0.0, "cost_Wi":0.0, "prob_failure":0.0, "has_bat_candidate":false, "has_gen_candidate":false, "has_pv_candidate":false, "max_pv_kW":0.0},
        {"id":2, "is_root":false, "demand_kW":100.0, "cost_Wi":1.0, "prob_failure":0.05, "has_bat_candidate":true, "has_gen_candidate":false, "has_pv_candidate":true, "max_pv_kW":50.0},
        {"id":3, "is_root":false, "demand_kW":100.0, "cost_Wi":1.0, "prob_failure":0.05, "has_bat_candidate":false, "has_gen_candidate":true, "has_pv_candidate":false, "max_pv_kW":0.0},
        {"id":4, "is_root":false, "demand_kW":100.0, "cost_Wi":1.0, "prob_failure":0.05, "has_bat_candidate":false, "has_gen_candidate":false, "has_pv_candidate":false, "max_pv_kW":0.0}
      ],
      "edges": [
        {"src":1, "dst":2, "length_km":5.0, "capacity":500.0, "prob_failure":0.0, "has_switch_candidate":false},
        {"src":2, "dst":3, "length_km":10.0, "capacity":500.0, "prob_failure":0.05, "has_switch_candidate":true},
        {"src":3, "dst":4, "length_km":2.0, "capacity":500.0, "prob_failure":0.05, "has_switch_candidate":true}
      ]
    }
    """
    path = joinpath(tmpdir, "test_grid.json")
    write(path, json_str)
    return path
end

# ═══════════════════════════════════════════════════════════════════════════════
# 1. TESTS : loader.jl
# ═══════════════════════════════════════════════════════════════════════════════

@testset "loader.jl" begin
    @testset "Parsing JSON → structures correctes avec Solaire et Racine" begin
        tmpdir = mktempdir()
        path   = make_test_json(tmpdir)
        grid   = load_reduced_graph(path)

        @test length(grid.nodes) == 4
        @test length(grid.edges) == 3

        # Substation (Racine)
        @test grid.nodes[1].is_root == true
        @test grid.nodes[1].demand_kW == 0.0

        # Noeud Solaire
        @test grid.nodes[2].has_pv_candidate == true
        @test grid.nodes[2].max_pv_kW == 50.0

        # Arêtes et Switch
        @test grid.edges[1].has_switch_candidate == false
        @test grid.edges[2].has_switch_candidate == true
        @test grid.edges[2].length_km == 10.0

        # Budgets séparés
        @test grid.budget_R  == 1e6
        @test grid.budget_PV == 5e5
        
        # Coûts globaux SOTA
        @test grid.cost_bat_kW == 371.0
        @test grid.cost_harden_km == 1_000_000.0
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 2. TESTS : helpers topologie
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Helpers topologie" begin
    grid = make_test_grid()

    @testset "in_edges et out_edges" begin
        @test in_edges(2, grid) == [1]
        @test out_edges(2, grid) == [2]
        @test sort(all_incident_edges(3, grid)) == [2, 3]
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TESTS : build_master_problem
# ═══════════════════════════════════════════════════════════════════════════════

@testset "build_master_problem" begin
    grid = make_test_grid()
    model, x_bat_kW, x_bat_kWh, x_gen_kW, x_pv_kW, x_H, x_SW, theta = build_master_problem(grid)

    @testset "Variables d'énergie et PV créées sur les bons noeuds" begin
        @test length(x_bat_kW) == 1
        @test length(x_bat_kWh) == 1
        @test length(x_pv_kW) == 1
    end

    @testset "Intégralité stricte du premier stade" begin
        # x_H et x_SW DOIVENT être binaires
        @test is_binary(x_H[1]) == true
        # Seules les arêtes candidates ont un switch
        sw_c = [e for e in 1:length(grid.edges) if grid.edges[e].has_switch_candidate]
        @test is_binary(x_SW[sw_c[1]]) == true
    end

    @testset "Contraintes de budgets" begin
        # Gurobi stocke toutes les contraintes affines <= Float64
        con_types = list_of_constraint_types(model)
        @test (AffExpr, MOI.LessThan{Float64}) in con_types
        cons = all_constraints(model, AffExpr, MOI.LessThan{Float64})
        # Au moins 2 budgets (Résilience et PV)
        @test length(cons) >= 2 
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 4. TESTS : solve_subproblem
# ═══════════════════════════════════════════════════════════════════════════════

@testset "solve_subproblem" begin
    grid = make_test_grid()

    # Mocks des investissements continus du Master (relaxés ou valeurs fixées)
    x_bat   = Dict(2 => 100.0)
    x_batE  = Dict(2 => 500.0) # kWh
    x_gen   = Dict(3 => 100.0)
    x_pv    = Dict(2 => 50.0)
    x_H     = [0.0, 0.0, 0.0]
    x_SW    = Dict(2 => 1.0, 3 => 1.0) # Switch fermés pour laisser passer le courant

    @testset "Panne totale mais batteries et PV suffisants" begin
        scenario = (
            edge_status = [1.0, 0.0, 0.0],  # Lignes coupées, isolation totale
            node_status = [1.0, 1.0, 1.0, 1.0],
            pv_availability = [0.0, 1.0, 0.0, 0.0] # Soleil au max sur le noeud 2
        )

        res = solve_subproblem(grid, scenario, x_bat, x_batE, x_gen, x_pv, x_H, x_SW)
        
        # Le noeud 2 survit grâce à sa batterie et son PV
        # Le noeud 4 meurt car isolé sans source
        @test res.obj > 0.0
        
        # Vérification de la séparation stricte des duals (Audit 2)
        @test length(res.d_bat_kW) == length(grid.nodes)
        @test length(res.d_bat_kWh) == length(grid.nodes)
        @test length(res.d_pv_kW) == length(grid.nodes)
    end
end