using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include("loader.jl")
include("model_IMN.jl")
include("recourse_RMN.jl")

function run_pipeline(grid_json_path::String, scenarios_json_path::String)
    println("--- 1. Ingestion des données ---")
    data = load_reduced_graph(grid_json_path)
    scenarios = load_scenarios(scenarios_json_path) # Chargement depuis Python
    
    println("--- 2. Lancement Décomposition de Benders ---")
    # run_benders gère maintenant les vrais gradients et variables multiples
    solution = run_benders(data, scenarios, max_iter=50, tol=1e-4)
    
    println("--- 3. Export des Résultats ---")
    if solution.UB < Inf
        export_solution_to_json(solution, "data/processed/julia_solution.json")
        println("Convergence réussie!")
    else
        println("Échec de l'optimisation.")
    end
end

run_pipeline("data/processed/reduced_grid.json", "data/processed/scenarios.json")