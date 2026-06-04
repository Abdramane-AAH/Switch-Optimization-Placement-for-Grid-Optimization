# utiliser pytest à la place

using CSV, DataFrames

# 1. Création des Nœuds (Bus)
# id : identifiant unique
# priority (Wi) : importance du délestage (ex: 10.0 pour un hôpital, 1.0 pour résidentiel)
nodes_data = DataFrame(
    id = [1, 2, 3, 4, 5],
    priority = [1.0, 10.0, 1.0, 5.0, 1.0] 
)

# 2. Création des Lignes (Edges)
# from, to : connectivité
# capacity (u_ij) : limite de flux
edges_data = DataFrame(
    from = [1, 1, 2, 2, 3, 4],
    to   = [2, 3, 4, 5, 4, 5],
    capacity = [50.0, 30.0, 40.0, 20.0, 25.0, 35.0]
)

# 3. Sauvegarde dans le dossier data/raw
# On s'assure que les dossiers existent
mkpath("../data/raw")

CSV.write("../data/raw/nodes.csv", nodes_data)
CSV.write("../data/raw/edges.csv", edges_data)

println("Fichiers de test créés dans data/raw/ : nodes.csv et edges.csv")