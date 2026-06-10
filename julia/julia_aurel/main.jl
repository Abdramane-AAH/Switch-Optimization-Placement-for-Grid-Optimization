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

# Fonction d'adaptation pour les petits graphes
function build_grid_data(nodes_df::DataFrame, edges_df::DataFrame)
    # Mapping 1:1 direct car le graphe est petit (pas de clustering)
    nodes = [SuperNode(
        row.node_id, 
        [row.node_id],             # Le mapping pointera vers lui-même
        row.is_root,
        row.demand_kW,
        row.cost_Wi,
        row.has_bat_candidate,
        row.has_gen_candidate,
        row.has_pv_candidate,
        row.max_pv_kW
    ) for row in eachrow(nodes_df)]

    edges = [ReducedEdge(
        row.source,
        row.target,
        row.edge_id,               # L'ID original de la ligne
        row.length_km,
        row.capacity,
        row.has_switch_candidate
    ) for row in eachrow(edges_df)]

    # On utilise ton constructeur avec les valeurs par défaut pour les coûts
    return GridData(nodes, edges)
end

# 3. Le Pipeline Principal
function run_pipeline(nodes_path, edges_path, scenarios_path)
    # Étape A : Ingestion
    nodes_df = load_nodes(nodes_path) 
    edges_df = load_edges(edges_path)
    raw_scenarios = load_raw_scenarios(scenarios_path)
    
    # Évaluation de la taille du graphe
    num_nodes = nrow(nodes_df)
    
    if num_nodes <= 35
        println("Log: Graphe restreint ($num_nodes nœuds). Exécution directe de Benders.")
        
        # Étape B alternative : Conversion et Optimisation exacte directe
        grid_data = build_grid_data(nodes_df, edges_df)
        
        # Exécution de Benders (défini dans model_IMN.jl)
        physical_plan = run_benders(grid_data, raw_scenarios, max_iter=50, tol=1e-4)
        
        # Étape E : Sauvegarde Directe
        export_physical_plan(physical_plan, "data/final/physical_plan_5N_100S.json")
        
    else
        println("Log: Graphe complexe ($num_nodes nœuds). Lancement des heuristiques de réduction.")
        
        # Étape B : Optimisation Globale (Cross-Entropy)
        best_config, macro_solution, final_super_nodes = run_cross_entropy(nodes_df, edges_df, raw_scenarios, k=10, G=3)
        
        # Étape C : Sauvegarde Macro
        export_macro_solution(macro_solution, final_super_nodes, best_config, "data/processed/optimal_macro.json")
        
        # Étape D : Unzipping Hiérarchique
        physical_plan = run_hierarchical_unzipping(macro_solution, final_super_nodes, nodes_df, edges_df, raw_scenarios)
        
        # Étape E : Sauvegarde Finale
        export_physical_plan(physical_plan, "data/final/physical_plan_5N_100S.json")
    end
    
    println("Pipeline terminé avec succès.")
end

# Exécution
@time run_pipeline("julia/julia_aurel/data/raw/5N-100S/nodes.csv", "julia/julia_aurel/data/raw/5N-100S/edges.csv", "julia/julia_aurel/data/raw/5N-100S/scenarios.json")