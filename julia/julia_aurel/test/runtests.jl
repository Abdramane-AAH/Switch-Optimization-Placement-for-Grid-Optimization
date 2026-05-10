using Test

# Importation de ton socle (pas besoin d'importer main.jl)
include("../src/core/types.jl")
include("../src/core/io.jl")
include("../src/physics/reducer.jl")
include("../src/physics/scenarios.jl")
include("../src/engine/worker.jl")
include("../src/engine/cross_entropy.jl")
include("../src/solvers/unzipper.jl")
# On n'inclut pas encore model_IMN.jl s'il n'est pas fini

@testset "Suite de Tests Deeptech Globale" begin
    
    @testset "Module CORE (I/O & Data)" begin
        include("core/test_io.jl")
    end

    @testset "Module PHYSICS (Graphes & Stochastique)" begin
        include("physics/test_reducer.jl")
        include("physics/test_scenarios.jl")
    end

    @testset "Module ENGINE (Méta-Heuristique)" begin
        include("engine/test_cross_entropy.jl")
    end

    @testset "Module SOLVERS (Désagrégation)" begin
        include("solvers/test_unzipper.jl")
    end

end