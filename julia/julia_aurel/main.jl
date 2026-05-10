# main.jl
using Distributed

# 1. Initialisation du Cluster
# (Si tu lances `julia main.jl` sans -p, on ajoute les workers ici, sinon on passe)
if nworkers() == 1
    addprocs(Sys.CPU_THREADS - 1) 
end

println("Démarrage de l'Usine avec $(nworkers()) workers.")

# 2. Chargement des dépendances sur TOUS les cœurs
@everywhere begin
    using DataFrames, CSV, StatsBase, JSON3, Graphs, JuMP, Gurobi
    # Création d'un environnement unique par cœur
    const GRB_ENV = Gurobi.Env()
    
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

# 3. Le Pipeline Principal (Anciennement run_stage_0)
function run_pipeline(nodes_path, edges_path, scenarios_path)
    # Étape A : Ingestion
    nodes_df = load_nodes(nodes_path) # (Fonctions fictives à mettre dans io.jl)
    edges_df = load_edges(edges_path)
    raw_scenarios = load_raw_scenarios(scenarios_path)
    
    # Étape B : Optimisation Globale (Cross-Entropy)
    best_config, macro_solution, final_super_nodes = run_cross_entropy(nodes_df, edges_df, raw_scenarios, k=20, G=5)
    
    # Étape C : Sauvegarde Macro
    export_macro_solution(macro_solution, final_super_nodes, best_config, "data/processed/optimal_macro.json")
    
    # Étape D : Unzipping Hiérarchique
    physical_plan = run_hierarchical_unzipping(macro_solution, final_super_nodes, nodes_df, edges_df, raw_scenarios)
    
    # Étape E : Sauvegarde Finale
    export_physical_plan(physical_plan, "data/final/physical_plan.json")
    
    println("Pipeline terminé avec succès.")
end

# Exécution
@time run_pipeline("data/raw/nodes.csv", "data/raw/edges.csv", "data/raw/scenarios.json")