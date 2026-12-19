# Dynamic Microgrid Resilience Optimization (`GridOptimization`)

[![CI](https://github.com/Abdramane-AAH/Switch-Optimization-Placement-for-Grid-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdramane-AAH/Switch-Optimization-Placement-for-Grid-Optimization/actions/workflows/ci.yml)
![Julia](https://img.shields.io/badge/Julia-1.10+-9558B2?logo=julia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Solver](https://img.shields.io/badge/Solver-HiGHS%20(Open--Source)-0F766E)

An end-to-end **Python + Julia** stochastic optimization engine for placing switches, batteries, generators, solar PV, and line hardening on electrical distribution networks to minimize expected weighted load shed under extreme outage scenarios.

Built directly on the two-stage stochastic mixed-integer formulation (`E-CD-LP`) of **Rossmann, Luedtke & Roald (*IJEPES*, 2026)**, this project explicitly tackles the open scalability bottleneck left as future work in the paper (which capped at IEEE 34-bus feeders with commercial Gurobi): a **Reduce → Cross-Entropy → Benders → Hierarchical Unzipper** pipeline powered by the open-source **HiGHS** solver, scaling cleanly up to **200-bus feeders** with 1.9×–2.8× speedups and full-network (`RM_N`) verification.

---

## Visual Overview: Three-Stage Optimization Pipeline

![Three-Stage Microgrid Optimization Pipeline](assets/graph_contraction_pipeline.png)

*Example on a 60-bus radial feeder: **(1)** Cross-Entropy selects 26 high-leverage cut edges; **(2)** unswitched zones are contracted by 55% into 27 super-nodes solved via HiGHS Benders; **(3)** the Hierarchical Unzipper disaggregates macro DER and switch budgets onto physical buses, achieving **-43.6% weighted load shed** when evaluated on the full unreduced physical network (`RM_N`).*

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     PYTHON ETL & SCENARIO ENGINE (python/src/)               │
│  IEEELoader (13/34/123/8500) / OpenDSS / CSV / GeoJSON                       │
│     ──▶ IndexMapper (contiguous 1..N) ──▶ FeatureEngineer (W_i, candidates)  │
│     ──▶ ArticleScenarioGenerator / MTBFScenarioGenerator                     │
│     ──▶ CSVExporter (nodes.csv, edges.csv) + JSONScenariosExporter (CRN)     │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ Strict deterministic/stochastic split
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│              JULIA STOCHASTIC OPTIMIZATION ENGINE (julia/src/)               │
│  Small grids (< 35 buses) ──────────────────────▶ Direct Benders (Exact)     │
│  Large grids (≥ 35 buses):                                                   │
│   Stage 0: Balanced Tree Bisection + Parallel Cross-Entropy (max_cuts)       │
│   Stage 1: O(V+E) Graph Contraction + Internal-Fault CRN Projection          │
│   Core   : Warm-Started HiGHS Benders Decomposition (IM_N / RM_N)            │
│   Stage 2: Hierarchical Smart Unzipper ──▶ Physical Plan + Exact RM_N Eval   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Key Engineering & Algorithmic Highlights

* **Exactness-Verified Open-Source Benders Engine (`julia/src/solvers/`):**
  * Implements the dual-end switch physics, line hardening, and fault-propagation constraints of Rossmann et al. (2026) in **JuMP + HiGHS** (zero proprietary license required).
  * Uses a **persistent warm-started LP subproblem pool (`SubproblemCache`)** updating constraint RHS in-place across iterations, plus MIP tolerance clamping to prevent artificial subproblem infeasibility.
  * Eliminates single-period battery `kW`/`kWh` dual degeneracy (`x_bat_kWh == x_bat_kW`), halving Benders iteration counts (`76 → 33` on `13N-20S`) while preserving mathematical equivalence.
* **Physics-Aware Graph Contraction & Disaggregation (`julia/src/physics/`, `engine/`):**
  * Preserves exact demand-weighted load criticality ($\sum d_i W_i$) across super-nodes and propagates unisolated internal line faults (`zone_fault`) so the macro solver prices cluster fragility accurately.
  * Combines **hierarchical balanced tree bisection** seeding with parallelized (`Distributed.pmap`) **Cross-Entropy** search and `max_cuts` cardinality control.
  * Disaggregates funded super-nodes back to physical buses (batteries, generators, PV, local sectionalizing switches, and hardening) via the **Hierarchical Unzipper**, then evaluates every final plan on the **full unreduced physical network (`RM_N`)**.
* **Modular Python Data & Simulation Pipeline (`python/src/`):**
  * Built on the **Chain of Responsibility** pattern (`Pipeline().add(...).run()`) supporting `pandapower` (IEEE 13), `OpenDSS` (IEEE 34 / 123 / 8500), CSV, and GeoJSON inputs.
  * Implements both the paper's Appendix B outage generator (`ArticleScenarioGenerator`) and a length-scaled reliability simulator (`MTBFScenarioGenerator`), enforcing Common Random Numbers (CRN) indexing guarantees.

---

## Mathematical Validation: Benders vs. Monolithic Extensive Form

Before scaling to large networks, the HiGHS Benders decomposition is verified against the exact monolithic **Extensive Form (EF)** MILP (`julia/test/solvers/test_benders_exactness.jl`) across all technologies (batteries, generators, PV, dual-end switches, and line hardening):

| Benchmark Instance | Extensive Form Optimum (`EF`) | HiGHS Benders (`UB`) | Relative Gap | Iterations |
| :--- | :---: | :---: | :---: | :---: |
| **Multi-Tech Stress Test** *(Bat + Gen + PV + 2×SW + Harden)* | `441.211031` | `441.211031` | **0.000%** | 23 |
| **`5N-20S`** *(CI-verified dataset)* | `5.565216` | `5.565216` | **0.000%** | 13 |
| **`8N-20S`** | `31.500000` | `31.500000` | **0.000%** | 46 |
| **`13N-20S`** | `263.803207` | `263.806616` | **0.001%** | 33 |

---

## Scaling Benchmarks (13 → 200 Buses)

![Scaling Benchmark 13 to 200 Buses](assets/scaling_benchmark.png)

Reproducible scaling study (`julia/scripts/benchmark_scaling.jl`, 4 workers, `K = 25` scenarios, outage rates & Table 7 costs from Rossmann et al. on synthetic radial feeders; **all plans evaluated identically on the full unreduced physical network `RM_N`**):

| Feeder Size | Compression (Super-Nodes) | Direct Benders *(30s cap)* | Pipeline *(Reduce → CE → Unzip)* | Speedup | True `RM_N` Shed Reduction *(Direct vs. Pipeline)* |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **13N** | -23.1% *(10 SN)* | 30.28s | **21.51s** | **1.4×** | -56.0% vs. **-59.2%** |
| **34N** *(paper max)* | -32.4% *(23 SN)* | 11.62s | **7.81s** | **1.5×** | **-33.8%** vs. -26.9% *(direct used `< 35N`)* |
| **60N** | -55.0% *(27 SN)* | 18.43s | **9.93s** | **1.9×** | -38.0% vs. **-43.6%** |
| **100N** | -69.0% *(31 SN)* | 30.31s *(cap)* | **10.84s** | **2.8×** | -39.1% vs. **-39.0%** *(+0.08% gap)* |
| **150N** | -76.7% *(35 SN)* | 30.64s *(cap)* | **12.57s** | **2.4×** | **-42.7%** vs. -36.3% |
| **200N** | -81.5% *(37 SN)* | 30.65s *(cap)* | **16.47s** | **1.9×** | -28.9% vs. **-28.6%** *(+0.34% gap)* |

**Contraction Granularity Insight (Panel C, 60N):** Over-compressing to 9–15 super-nodes slows total runtime (20–32s) because disaggregation shifts the combinatorial burden onto the local Unzipper; keeping **21–29 super-nodes** hits a clear sweet spot (**11.9–13.1s**, **-41.4% load shed**), directly quantifying the aggregation trade-off proposed in Section 5 of Rossmann et al. (2026).

---

## Repository Structure

```text
.
├── assets/                          # Publication-ready benchmark & pipeline figures
├── julia/
│   ├── Project.toml                 # Self-contained open-source Julia environment (JuMP + HiGHS)
│   ├── main.jl                      # End-to-end CLI entrypoint (auto-routes < 35N direct vs. reduced)
│   ├── src/
│   │   ├── GridOptimization.jl      # Package module & exports
│   │   ├── core/                    # Data structures (SuperNode, GridData, RawScenario) & I/O
│   │   ├── engine/                  # Parallel Cross-Entropy search, balanced tree bisection & workers
│   │   ├── physics/                 # O(V+E) topological contraction & internal-fault CRN projection
│   │   └── solvers/                 # Warm-started HiGHS Benders (IM_N / RM_N) & Hierarchical Unzipper
│   ├── scripts/benchmark_scaling.jl # Reproducible 13–200N scaling & 60N granularity benchmark
│   └── test/                        # Unit, integration, and EF exactness test suite (Pkg.test())
├── python/
│   ├── requirements.txt             # Python dependencies (pandapower, networkx, opendssdirect, etc.)
│   ├── src/                         # Chain of Responsibility ETL, feature engineering & simulators
│   └── tests/                       # Unit tests for loaders, index mapping, and feature engineering
├── results/                         # Raw CSV/JSON outputs from the scaling benchmark
└── scripts/plot_benchmarks.py       # Script regenerating all figures in assets/
```

---

## Quickstart

### 1. Run the Julia Optimization Engine & Test Suite

```bash
# Instantiate dependencies
julia --project=julia -e 'using Pkg; Pkg.instantiate()'

# Run the full unit, integration, and Benders-vs-EF exactness test suite
julia --project=julia -e 'using Pkg; Pkg.test()'

# Run the end-to-end pipeline on the bundled 5N-20S dataset
julia --project=julia julia/main.jl
```

### 2. Reproduce the 13 → 200-Bus Benchmark & Visuals

```bash
julia --project=julia julia/scripts/benchmark_scaling.jl
python scripts/plot_benchmarks.py
```

### 3. Run the Python ETL & Scenario Generation Pipeline

```bash
pip install -r python/requirements.txt
```

```python
import sys
sys.path.append("python/src")

from pipeline import Pipeline
from loader import IEEELoader
from mapper import IndexMapper
from features import FeatureEngineer
from paper_simulation import ArticleScenarioGenerator
from exporter import CSVExporter
from json_exporter import JSONScenariosExporter

context = (
    Pipeline()
    .add(IEEELoader("ieee13"))
    .add(IndexMapper())
    .add(FeatureEngineer())
    .add(ArticleScenarioGenerator(n_scenarios=20, duration_profile="medium", random_seed=42))
    .add(CSVExporter("data/output/"))
    .add(JSONScenariosExporter("data/output/scenarios.json", csv_dir="data/output/"))
    .run()
)
```

---

## Reference & Credits

* **Scientific Foundation:** Rossmann, N., Luedtke, J., & Roald, L. A. (2026). *Optimization of Investments for Dynamic Microgrids to Enhance Distribution Grid Resilience*. International Journal of Electrical Power & Energy Systems (IJEPES).
* **Contributors:** Built collaboratively by **Aurélien Babic** (Julia graph contraction, Cross-Entropy, HiGHS Benders optimization & scaling benchmarks), **Abderrahmane** (Python ETL Chain of Responsibility, IEEE/OpenDSS loaders & Monte Carlo simulators), and **Maxime** (initial stochastic Benders formulation & code review).