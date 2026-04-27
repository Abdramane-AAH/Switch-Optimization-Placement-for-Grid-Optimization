using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include("loader.jl")
include("simulation.jl")
include("model_IMN.jl")
include("recourse_RMN.jl")

# 1. Setup
data = load_network_data("data/raw/nodes.csv", "data/raw/edges.csv")
scenarios = generate_scenarios(data, 10, 0.2)
K = length(scenarios)

# 2. Initialisation Master
master, x, theta = build_master_problem(data)

println("\n--- Lancement de la Décomposition de Benders ---")

max_iter = 10
# ... (début de la boucle Benders)
for iter in 1:max_iter
    optimize!(master)
    
    current_x = value.(x)
    current_theta = value(theta)
    
    costs = zeros(K)
    # On va stocker la somme des (duaux * coefficient_de_x)
    # Dans notre subproblem, x réduit la demande de 5 unités.
    # Le dual est associé à la contrainte : ... == 10 - 5x
    # La pente par rapport à x est donc : dual * (-5)
    total_dual_effect = zeros(nv(data.graph))
    
    for k in 1:K
        cost, duals = solve_subproblem(data, scenarios[k], current_x)
        costs[k] = cost
        # Sensibilité du coût par rapport à x[i]
        for i in 1:nv(data.graph)
            total_dual_effect[i] += duals[i] * (-5.0) 
        end
    end
    
    avg_cost = sum(costs) / K
    avg_dual_slope = total_dual_effect / K
    
    println("Iter $iter : Obj Master = $(objective_value(master)) | E[Recours] = $avg_cost")
    
    if abs(avg_cost - current_theta) < 0.1 || iter == max_iter
        println("Fin de l'optimisation.")
        break
    end
    
    # AJOUT DE LA VRAIE COUPE DE BENDERS
    @constraint(master, theta >= avg_cost + sum(avg_dual_slope[i] * (x[i] - current_x[i]) for i in 1:nv(data.graph)))
end

# Juste après la boucle, on relance pour avoir les valeurs finales propres
optimize!(master) 

# ... (Affichage final)

# 3. Résultat Final
println("\n--- Décision d'investissement finale ---")
decisions = value.(x)
for i in 1:nv(data.graph)
    if decisions[i] > 0.5
        println("✅ Nœud $i : INSTALLER PROTECTION (Priorité : $(data.nodes_priority[i]))")
    else
        println("❌ Nœud $i : Rien")
    end
end
println("Estimation du coût total (Investissement + Risque) : ", objective_value(master))