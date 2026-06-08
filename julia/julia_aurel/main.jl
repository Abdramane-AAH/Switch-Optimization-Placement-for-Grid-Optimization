# main.jl
using Distributed

# 1. Initialisation du Cluster
if nworkers() == 1
    # Remplace Sys.CPU_THREADS - 1 par un petit nombre fixe
    addprocs(4) 
end

println("Démarrage de l'Usine avec $(nworkers()) workers.")

# 2. Chargement des dépendances sur TOUS les cœurs
@everywhere begin
    using DataFrames, CSV, StatsBase, JSON3, Graphs, JuMP, HiGHS
    
    # L'environnement Gurobi a été supprimé ici
    
    include("src/core/types.jl")
    include("src/physics/reducer.jl")
    include("src/physics/scenarios.jl")
    include("src/solvers/model_IMN.jl")
    include("src/solvers/recourse_RMN.jl")
    include("src/engine/worker.jl")
end

# Chargement des modules utiles uniquement sur le Master (Core 1)
include("src/core/io.jl")
include("src/engine/cross_entropy.jl")
include("src/solvers/unzipper.jl")

# 3. Le Pipeline Principal
function run_pipeline(nodes_path, edges_path, scenarios_path)
    # Étape A : Ingestion
    nodes_df = load_nodes(nodes_path) 
    edges_df = load_edges(edges_path)
    raw_scenarios = load_raw_scenarios(scenarios_path)
    
    # Étape B : Optimisation Globale (Cross-Entropy)
    best_config, macro_solution, final_super_nodes = run_cross_entropy(nodes_df, edges_df, raw_scenarios, k=10, G=3)
    
    # Étape C : Sauvegarde Macro
    export_macro_solution(macro_solution, final_super_nodes, best_config, "data/processed/optimal_macro.json")
    
    # Étape D : Unzipping Hiérarchique
    physical_plan = run_hierarchical_unzipping(macro_solution, final_super_nodes, nodes_df, edges_df, raw_scenarios)
    
    # Étape E : Sauvegarde Finale
    export_physical_plan(physical_plan, "data/final/physical_plan.json")
    
    println("Pipeline terminé avec succès.")
end

# Exécution
@time run_pipeline("julia/julia_aurel/data/raw/nodes.csv", "julia/julia_aurel/data/raw/edges.csv", "julia/julia_aurel/data/raw/scenarios.json")