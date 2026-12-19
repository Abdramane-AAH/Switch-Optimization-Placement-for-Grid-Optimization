using Test
using DataFrames
using Graphs
using JSON3
using GridOptimization

@testset "GridOptimization Test Suite" begin
    @testset "Core (I/O & Schema)" begin
        include("core/test_io.jl")
    end

    @testset "Physics (Graph Contraction & CRN Scenarios)" begin
        include("physics/test_reducer.jl")
        include("physics/test_scenarios.jl")
    end

    @testset "Engine (Worker & Cross-Entropy)" begin
        include("engine/test_worker.jl")
        include("engine/test_cross_entropy.jl")
    end

    @testset "Solvers (Unzipper & HiGHS Benders Integration)" begin
        include("solvers/test_unzipper.jl")
        include("solvers/test_benders_integration.jl")
        include("solvers/test_benders_exactness.jl")
    end
end