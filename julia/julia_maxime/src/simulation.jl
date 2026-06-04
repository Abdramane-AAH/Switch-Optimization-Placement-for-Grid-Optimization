# utiliser les scénarios d'abder

using Random

# Structure pour un scénario
struct Scenario
    id::Int
    line_status::Dict{Edge, Bool} # true = marche, false = en panne
    solar_availability::Float64   # facteur entre 0 et 1
end

function generate_scenarios(grid_data, K::Int, p_failure::Float64)
    scenarios = []
    edges_list = collect(edges(grid_data.graph))
    
    for k in 1:K
        status = Dict{Edge, Bool}()
        for edge in edges_list
            # Si le nombre aléatoire < p_failure, la ligne tombe
            status[edge] = rand() > p_failure 
        end
        
        # On ajoute un peu de variabilité solaire (optionnel pour l'instant)
        solar = 0.5 + 0.5 * rand() 
        
        push!(scenarios, Scenario(k, status, solar))
    end
    
    println("$K scénarios générés avec une probabilité de panne de $p_failure.")
    return scenarios
end