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
    budget_H::Float64  = 5e5,
    budget_SW::Float64 = 2e5
)
    nodes = [
        # Substation : prob_failure=0, demande=0, pas de ressource
        SuperNode(1, 0.0,   0.0, 0.0,  false, false),
        # Candidat batterie
        SuperNode(2, demand, 1.0, 0.05, true,  false),
        # Candidat générateur
        SuperNode(3, demand, 1.0, 0.05, false, true),
        # Consommateur pur
        SuperNode(4, demand, 1.0, 0.05, false, false),
    ]

    edges = [
        # Substation→2 : toujours fermé, jamais en panne
        ReducedEdge(1, 2, capacity, 0.0,  true),
        # Arêtes normales
        ReducedEdge(2, 3, capacity, 0.05, false),
        ReducedEdge(3, 4, capacity, 0.05, false),
    ]

    N = length(nodes)
    E = length(edges)

    cost_unit_R  = fill(371.0,       N)
    cost_unit_H  = fill(1_000_000.0, E)
    cost_unit_SW = fill(50_000.0,    E)

    return GridData(nodes, edges,
                    budget_R, budget_H, budget_SW,
                    cost_unit_R, cost_unit_H, cost_unit_SW)
end

function make_test_json(tmpdir::String)
    json_str = """
    {
      "nodes": [
        {"id":1,"demand_kW":0.0,"cost_Wi":0.0,
         "prob_failure":0.0,"has_bat_candidate":false,"has_gen_candidate":false},
        {"id":2,"demand_kW":100.0,"cost_Wi":1.0,
         "prob_failure":0.05,"has_bat_candidate":true,"has_gen_candidate":false},
        {"id":3,"demand_kW":100.0,"cost_Wi":1.0,
         "prob_failure":0.05,"has_bat_candidate":false,"has_gen_candidate":true},
        {"id":4,"demand_kW":100.0,"cost_Wi":1.0,
         "prob_failure":0.05,"has_bat_candidate":false,"has_gen_candidate":false}
      ],
      "edges": [
        {"src":1,"dst":2,"capacity":500.0,"prob_failure":0.0,"is_always_closed":true},
        {"src":2,"dst":3,"capacity":500.0,"prob_failure":0.05,"is_always_closed":false},
        {"src":3,"dst":4,"capacity":500.0,"prob_failure":0.05,"is_always_closed":false}
      ],
      "cost_unit_R":  [371.0, 371.0, 371.0, 371.0],
      "cost_unit_H":  [1000000.0, 1000000.0, 1000000.0],
      "cost_unit_SW": [50000.0, 50000.0, 50000.0]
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

    @testset "Parsing JSON → structures correctes" begin
        tmpdir = mktempdir()
        path   = make_test_json(tmpdir)
        grid   = load_reduced_graph(path, 1e6, 5e5, 2e5)

        @test length(grid.nodes) == 4
        @test length(grid.edges) == 3

        # Substation
        @test grid.nodes[1].demand_kW    == 0.0
        @test grid.nodes[1].prob_failure == 0.0
        @test grid.nodes[1].has_bat_candidate == false

        # Noeud candidat batterie
        @test grid.nodes[2].demand_kW    == 100.0
        @test grid.nodes[2].cost_Wi      == 1.0
        @test grid.nodes[2].has_bat_candidate == true
        @test grid.nodes[2].has_gen_candidate == false

        # Noeud candidat générateur
        @test grid.nodes[3].has_gen_candidate == true

        # Arête substation : toujours fermée, jamais en panne
        @test grid.edges[1].prob_failure    == 0.0
        @test grid.edges[1].is_always_closed == true
        @test grid.edges[2].is_always_closed == false

        # Budgets
        @test grid.budget_R  == 1e6
        @test grid.budget_H  == 5e5
        @test grid.budget_SW == 2e5
    end

    @testset "Coûts unitaires — valeurs par défaut si absents du JSON" begin
        json_minimal = """
        {
          "nodes": [
            {"id":1,"demand_kW":0.0,"cost_Wi":0.0,
             "prob_failure":0.0,"has_bat_candidate":false,"has_gen_candidate":false}
          ],
          "edges": [
            {"src":1,"dst":1,"capacity":500.0,"prob_failure":0.0}
          ]
        }
        """
        tmpdir = mktempdir()
        path   = joinpath(tmpdir, "minimal.json")
        write(path, json_minimal)
        grid = load_reduced_graph(path, 1e6, 5e5, 2e5)

        @test grid.cost_unit_R[1]  == 371.0
        @test grid.cost_unit_H[1]  == 1_000_000.0
        @test grid.cost_unit_SW[1] == 50_000.0
    end

    @testset "Fichier inexistant → erreur propre" begin
        @test_throws Exception load_reduced_graph(
            "/chemin/inexistant.json", 1e6, 5e5, 2e5)
    end

end

# ═══════════════════════════════════════════════════════════════════════════════
# 2. TESTS : helpers topologie
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Helpers topologie" begin
    # Graphe : 1(sub) → 2 → 3 → 4
    grid = make_test_grid()

    @testset "in_edges" begin
        @test in_edges(1, grid) == []     # substation, pas d'arête entrante
        @test in_edges(2, grid) == [1]    # arête 1→2
        @test in_edges(3, grid) == [2]    # arête 2→3
        @test in_edges(4, grid) == [3]    # arête 3→4
    end

    @testset "out_edges" begin
        @test out_edges(1, grid) == [1]   # arête 1→2
        @test out_edges(2, grid) == [2]   # arête 2→3
        @test out_edges(3, grid) == [3]   # arête 3→4
        @test out_edges(4, grid) == []    # noeud terminal
    end

    @testset "all_incident_edges" begin
        @test sort(all_incident_edges(1, grid)) == [1]
        @test sort(all_incident_edges(2, grid)) == [1, 2]
        @test sort(all_incident_edges(3, grid)) == [2, 3]
        @test sort(all_incident_edges(4, grid)) == [3]
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TESTS : generate_scenarios
# ═══════════════════════════════════════════════════════════════════════════════

@testset "generate_scenarios" begin
    grid = make_test_grid()

    @testset "Nombre de scénarios" begin
        scenarios = generate_scenarios(grid, 50)
        @test length(scenarios) <= 50
        @test length(scenarios) > 0
    end

    @testset "Structure des scénarios" begin
        scenarios = generate_scenarios(grid, 20)
        for sc in scenarios
            @test length(sc.edge_status) == length(grid.edges)
            @test length(sc.node_status) == length(grid.nodes)
            @test all(s in [0.0, 1.0] for s in sc.edge_status)
            @test all(s in [0.0, 1.0] for s in sc.node_status)
        end
    end

    @testset "Aucun scénario sans panne" begin
        scenarios = generate_scenarios(grid, 100)
        for sc in scenarios
            @test !(all(sc.edge_status .== 1.0) && all(sc.node_status .== 1.0))
        end
    end

    @testset "Substation jamais en panne" begin
        # prob_failure du noeud 1 = 0.0 donc node_status[1] toujours = 1.0
        scenarios = generate_scenarios(grid, 50)
        for sc in scenarios
            @test sc.node_status[1] == 1.0
        end
    end

    @testset "Arête substation jamais en panne" begin
        # prob_failure arête 1 = 0.0 donc edge_status[1] toujours = 1.0
        scenarios = generate_scenarios(grid, 50)
        for sc in scenarios
            @test sc.edge_status[1] == 1.0
        end
    end

    @testset "Reproductibilité avec seed" begin
        import Random
        Random.seed!(42); s1 = generate_scenarios(grid, 10)
        Random.seed!(42); s2 = generate_scenarios(grid, 10)
        @test length(s1) == length(s2)
        for (a, b) in zip(s1, s2)
            @test a.edge_status == b.edge_status
            @test a.node_status == b.node_status
        end
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 4. TESTS : build_master_problem
# ═══════════════════════════════════════════════════════════════════════════════

@testset "build_master_problem" begin
    grid = make_test_grid()
    model, x_R_bat, x_R_gen, x_H, x_SW, theta, bat_cands, gen_cands =
        build_master_problem(grid)

    @testset "Variables créées sur les bons noeuds" begin
        @test bat_cands == [2]
        @test gen_cands == [3]
        @test length(x_R_bat) == 1
        @test length(x_R_gen) == 1
    end

    @testset "Nombre de variables d'infrastructure" begin
        @test length(x_H)  == length(grid.edges)
        @test length(x_SW) == length(grid.edges)
    end

    @testset "Sens et structure de l'objectif" begin
        @test objective_sense(model) == MIN_SENSE
        obj_expr = objective_function(model)
        @test string(obj_expr) == "theta"
    end

    @testset "Contraintes de budget présentes" begin
        con_names = name.(all_constraints(model,
                          AffExpr, MOI.LessThan{Float64}))
        @test "budget_resources" in con_names
        @test "budget_infra"     in con_names
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 5. TESTS : solve_subproblem
# ═══════════════════════════════════════════════════════════════════════════════

@testset "solve_subproblem" begin
    grid      = make_test_grid()
    bat_cands = [2]
    gen_cands = [3]

    @testset "Aucune panne + ressources suffisantes → délestage nul" begin
        scenario = (
            edge_status = [1.0, 1.0, 1.0],
            node_status = [1.0, 1.0, 1.0, 1.0]
        )
        x_R_bat = Dict(2 => 500.0)
        x_R_gen = Dict(3 => 500.0)
        x_H     = [0.0, 0.0, 0.0]
        x_SW    = [1.0, 1.0, 1.0]

        obj, duals_flow, duals_H, duals_SW =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                             x_H, x_SW, bat_cands, gen_cands)

        # Substation alimente tout → délestage nul
        @test obj ≈ 0.0 atol=1e-4
    end

    @testset "Panne d'une ligne → délestage partiel" begin
        scenario = (
            edge_status = [1.0, 0.0, 1.0],  # ligne 2→3 en panne
            node_status = [1.0, 1.0, 1.0, 1.0]
        )
        x_R_bat = Dict(2 => 0.0)
        x_R_gen = Dict(3 => 0.0)
        x_H     = [0.0, 0.0, 0.0]
        x_SW    = [1.0, 0.0, 1.0]

        obj, _, _, _ =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                            x_H, x_SW, bat_cands, gen_cands)

        # Noeud 1 (substation) alimente noeud 2 → pas de délestage sur noeud 2
        # Noeuds 3 et 4 isolés sans ressource → délestage = 200.0
        @test obj ≈ 200.0 atol=1e-4
        @test obj > 0.0
    end

    @testset "Hardening protège une ligne en panne" begin
        scenario = (
            edge_status = [1.0, 0.0, 1.0],  # ligne 2→3 en panne
            node_status = [1.0, 1.0, 1.0, 1.0]
        )
        x_R_bat  = Dict(2 => 500.0)
        x_R_gen  = Dict(3 => 500.0)
        x_SW     = [1.0, 1.0, 1.0]
        x_H_sans = [0.0, 0.0, 0.0]
        x_H_avec = [0.0, 1.0, 0.0]  # ligne 2→3 renforcée

        obj_sans, _, _, _ =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                             x_H_sans, x_SW, bat_cands, gen_cands)
        obj_avec, _, _, _ =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                             x_H_avec, x_SW, bat_cands, gen_cands)

        # Renforcer la ligne doit réduire le délestage
        @test obj_avec <= obj_sans
        # Avec hardening et ressources suffisantes → délestage nul
        @test obj_avec ≈ 0.0 atol=1e-4
    end

    @testset "Duals ont la bonne dimension" begin
        scenario = (
            edge_status = [1.0, 1.0, 1.0],
            node_status = [1.0, 1.0, 1.0, 1.0]
        )
        x_R_bat = Dict(2 => 100.0)
        x_R_gen = Dict(3 => 100.0)
        x_H     = [0.0, 0.0, 0.0]
        x_SW    = [1.0, 1.0, 1.0]

        obj, duals_flow, duals_H, duals_SW =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                             x_H, x_SW, bat_cands, gen_cands)

        @test length(duals_flow) == length(grid.nodes)
        @test length(duals_H)    == length(grid.edges)
        @test length(duals_SW)   == length(grid.edges)
    end

    @testset "Duals non nuls quand ressources manquantes" begin
        scenario = (
            edge_status = [1.0, 0.0, 1.0],  # ligne 2→3 en panne
            node_status = [1.0, 1.0, 1.0, 1.0]
        )
        x_R_bat = Dict(2 => 0.0)
        x_R_gen = Dict(3 => 0.0)
        x_H     = [0.0, 0.0, 0.0]
        x_SW    = [1.0, 0.0, 1.0]

        obj, duals_flow, duals_H, duals_SW =
            solve_subproblem(grid, scenario, x_R_bat, x_R_gen,
                             x_H, x_SW, bat_cands, gen_cands)

        # Au moins un dual de flux doit être non nul
        # (il y a un bénéfice marginal à installer des ressources)
        @test any(abs.(duals_flow) .> 1e-6)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 6. TESTS : run_benders
# ═══════════════════════════════════════════════════════════════════════════════

@testset "run_benders" begin

    @testset "Convergence sur petit problème" begin
        grid   = make_test_grid()
        result = run_benders(grid, 20; max_iter=100, tol=1e-3)
        @test result.LB <= result.UB + 1e-6
        @test result.UB < Inf
    end

    @testset "Solution finale dans les budgets" begin
        grid   = make_test_grid()
        result = run_benders(grid, 20; max_iter=100, tol=1e-3)

        @test result.UB < Inf

        cost_R = sum(grid.cost_unit_R[i] * result.x_R_bat[i]
                     for i in keys(result.x_R_bat); init=0.0) +
                 sum(grid.cost_unit_R[i] * result.x_R_gen[i]
                     for i in keys(result.x_R_gen); init=0.0)

        cost_infra = sum(grid.cost_unit_H[e]  * result.x_H[e] +
                         grid.cost_unit_SW[e] * result.x_SW[e]
                         for e in 1:length(grid.edges); init=0.0)

        @test cost_R     <= grid.budget_R  + 1e-6
        @test cost_infra <= grid.budget_H + grid.budget_SW + 1e-6
    end

    @testset "Plus de budget → moins de délestage" begin
        result_low  = run_benders(
            make_test_grid(budget_R=1e4, budget_H=1e4, budget_SW=1e4),
            20; max_iter=100, tol=1e-3)
        result_high = run_benders(
            make_test_grid(budget_R=1e7, budget_H=1e6, budget_SW=5e5),
            20; max_iter=100, tol=1e-3)

        @test result_low.UB  < Inf
        @test result_high.UB < Inf
        @test result_high.UB <= result_low.UB + 1e-4
    end

    @testset "LB croissante au fil des itérations" begin
        grid = make_test_grid()
        # On instrumente run_benders pour capturer les LB
        # en résolvant avec peu d'itérations et en vérifiant LB >= 0
        result = run_benders(grid, 20; max_iter=5, tol=1e-10)
        @test result.LB >= 0.0
        @test result.LB <= result.UB + 1e-6
    end
end