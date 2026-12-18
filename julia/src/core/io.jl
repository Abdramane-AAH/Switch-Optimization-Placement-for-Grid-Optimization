"""
Module I/O : Responsable exclusif des interactions avec le disque dur.
Aucun calcul mathématique ou logique métier ne doit se trouver ici.
"""

"""
Lit le JSON de scénarios d'Abder et le charge en RAM sous forme de structures typées.
Optimisé avec pré-allocation mémoire.
"""
function load_raw_scenarios(filepath::String)
    # Lecture brute du fichier
    json_bytes = read(filepath)
    parsed_data = JSON3.read(json_bytes)
    
    K = length(parsed_data)
    
    # Pré-allocation stricte en RAM (O(1) en allocation spatiale)
    scenarios = Vector{RawScenario}(undef, K)
    
    for i in 1:K
        scen = parsed_data[i]
        
        scenarios[i] = RawScenario(
            Vector{Float64}(scen.node_failures),
            Vector{Float64}(scen.edge_failures),
            Vector{Float64}(scen.node_demands_kW)
        )
    end
    
    return scenarios
end

"""
Sauvegarde la solution macroscopique (Étage 1) pour l'audit et le point de reprise.
"""
function export_macro_solution(solution, super_nodes, config, filepath::String)
    output = Dict(
        "switch_configuration" => config,
        "expected_load_shed" => solution.UB,
        "investments" => Dict(
            "batteries_kW" => solution.x_R_bat,
            "generators_kW" => solution.x_R_gen,
            "hardening" => solution.x_H,
            "switches" => solution.x_SW
        ),
        "super_nodes_mapping" => Dict(
            sn.id => sn.original_nodes for sn in super_nodes
        )
    )
    
    # Création du dossier cible s'il n'existe pas
    dir = dirname(filepath)
    if !isdir(dir)
        mkpath(dir)
    end
    
    open(filepath, "w") do f
        JSON3.write(f, output)
    end
end


using CSV, DataFrames, JSON3

"""
Charge le fichier des nœuds sous forme de DataFrame.
"""
function load_nodes(path::String)
    if !isfile(path)
        error("Fichier introuvable : $path")
    end
    return CSV.read(path, DataFrame)
end

"""
Charge le fichier des arêtes sous forme de DataFrame.
"""
function load_edges(path::String)
    if !isfile(path)
        error("Fichier introuvable : $path")
    end
    return CSV.read(path, DataFrame)
end

"""
Charge les scénarios stochastiques depuis le JSON.
Retourne un objet JSON3 (tableau d'objets) itérable.
"""
function load_raw_scenarios(path::String)
    if !isfile(path)
        error("Fichier introuvable : $path")
    end
    json_string = read(path, String)
    return JSON3.read(json_string)
end

"""
Sauvegarde la solution physique finale (Plan d'investissement au niveau des nœuds originaux).
"""
function export_physical_plan(plan, filepath::String)
    # Création du dossier cible s'il n'existe pas
    dir = dirname(filepath)
    if !isdir(dir)
        mkpath(dir)
    end
    
    # Écriture du dictionnaire/NamedTuple en JSON
    open(filepath, "w") do f
        JSON3.write(f, plan)
    end
    println("Log: Plan physique sauvegardé avec succès dans $filepath")
end