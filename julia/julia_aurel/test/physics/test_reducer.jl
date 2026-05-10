using Test
using DataFrames
using Graphs

# On importe les fondations
include("../../src/core/types.jl")
include("../../src/physics/reducer.jl")

@testset "Module PHYSICS : Tests du Réducteur Topologique" begin

    @testset "Fracture et Agrégation d'un réseau linéaire" begin
        
        # 1. ARRANGE : Création d'un réseau 1 -- 2 -- 3 -- 4
        # On donne des propriétés très asymétriques pour vérifier l'agrégation
        nodes_df = DataFrame(
            id = [1, 2, 3, 4],
            demand_kW = [10.0, 20.0, 100.0, 200.0], # Somme Zone 1 = 30, Somme Zone 2 = 300
            cost_Wi = [1.0, 1.0, 5.0, 5.0],         # Somme Zone 1 = 2,  Somme Zone 2 = 10
            is_root = [1, 0, 0, 0],                 # Seule la Zone 1 a la racine
            is_bat_candidate = [0, 1, 0, 0],        # Seule la Zone 1 peut avoir une batterie
            is_gen_candidate = [0, 0, 1, 0],        # Seule la Zone 2 peut avoir un générateur
            is_pv_candidate = [0, 0, 0, 1],         # Seule la Zone 2 peut avoir du PV
            max_pv_kW = [0.0, 0.0, 0.0, 50.0]       # Le PV est sur le nœud 4
        )

        edges_df = DataFrame(
            edge_id = [101, 102, 103], # IDs arbitraires
            source = [1, 2, 3],
            target = [2, 3, 4],
            length_km = [5.0, 10.0, 5.0],
            capacity = [1000.0, 1000.0, 1000.0]
        )

        # La Configuration : L'heuristique a décidé de couper l'arête du milieu (ID 102)
        config_edge_ids = [102]

        # 2. ACT : On passe ça dans ton compresseur
        super_nodes, reduced_edges, zones, mask = reduce_topology(nodes_df, edges_df, config_edge_ids)

        # 3. ASSERT : Le Tribunal de la Physique

        # A. La topologie de base
        @test length(super_nodes) == 2 # Le réseau a bien été coupé en deux
        @test length(reduced_edges) == 1 # Il ne reste qu'une seule "macro-arête"
        
        # B. Le Masque de traduction stochastique
        # L'arête ID 102 était à l'index 2 du DataFrame. Le masque doit avoir capturé ça.
        @test mask == [2]

        # Identifier qui est la Zone 1 et la Zone 2 (l'ordre de connected_components n'est pas garanti, 
        # on doit donc les trier ou les chercher dynamiquement par leur demande)
        sn_root = findfirst(sn -> sn.is_root == true, super_nodes)
        sn_island = findfirst(sn -> sn.is_root == false, super_nodes)
        
        # C. L'Agrégation Mathématique (SuperNode avec la racine)
        # Nœuds 1 et 2
        @test super_nodes[sn_root].demand_kW == 30.0
        @test super_nodes[sn_root].cost_Wi == 2.0
        @test super_nodes[sn_root].has_bat_candidate == true
        @test super_nodes[sn_root].has_gen_candidate == false

        # D. L'Agrégation Mathématique (SuperNode îloté)
        # Nœuds 3 et 4
        @test super_nodes[sn_island].demand_kW == 300.0
        @test super_nodes[sn_island].cost_Wi == 10.0
        @test super_nodes[sn_island].has_gen_candidate == true
        @test super_nodes[sn_island].has_pv_candidate == true
        @test super_nodes[sn_island].max_pv_kW == 50.0
    end
end