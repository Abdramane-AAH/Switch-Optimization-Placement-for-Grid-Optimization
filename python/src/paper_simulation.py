"""
simulation_article.py

Exact reproduction of the scenario generation methodology described in
Rossmann et al. (2026), Appendix B and Section 4.1, adapted to the CRN
architecture and Energy Approximation mode (Mode E).

ArticleScenarioGenerator : pipeline block
    Generates K independent outage scenarios following the paper's stochastic
    model. Scenarios are stored in context for downstream JSONScenariosExporter.

    IMPORTANT — CRN Architecture:
    This block does NOT inject prob_failure into the graph object.
    The graph remains a deterministic physical referential.
    All stochastic data lives exclusively in context["scenarios"].

    Energy Approximation (Mode E):
    Temporal demand series are integrated into a single energy value per node
    per scenario: E_{i,s} = D_{i,base} × Σ_{t=1}^{T_s} ξ^D_{i,t}
    This avoids RAM saturation from multi-period temporal parsing in Julia.

    Reads  context["graph"]     — enriched graph from FeatureEngineer
    Writes context["scenarios"] — list of K scenario dicts

Scenario generation rules (Appendix B):
    Line outages  : Bernoulli(0.05) per line. Zero-outage scenarios rejected.
    Node outages  : Bernoulli(0.5) substation, Bernoulli(0.05) others.
    Duration T_k  : sampled from short / medium / long distribution (Table 6).
    Demand ξ^D_it : normal(1.0, 0.1) multiplicative factor per node per period.
    Energy E_{i,s}: D_{i,base} × sum of demand factors over T_s periods.

Duration distributions (Table 6):
    short  : 1(10%) 2(20%) 6(50%) 12(20%) 24(0%)
    medium : 1(10%) 2(20%) 6(40%) 12(20%) 24(10%)
    long   : 1(20%) 2(20%) 6(20%) 12(20%) 24(20%)

Context keys written:
    scenarios : list[dict] with keys:
        duration        : int
        starting_hour   : int
        line_outages    : dict { (u,v) → bool }
        node_outages    : dict { node → bool }
        node_energy_kWh : dict { node → float } — integrated energy (Mode E)
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from base_handler import Handler


_DURATION_DISTRIBUTIONS = {
    "short":  {1: 0.10, 2: 0.20, 6: 0.50, 12: 0.20, 24: 0.00},
    "medium": {1: 0.10, 2: 0.20, 6: 0.40, 12: 0.20, 24: 0.10},
    "long":   {1: 0.20, 2: 0.20, 6: 0.20, 12: 0.20, 24: 0.20},
}

_LINE_FAILURE_PROBABILITY       = 0.05
_NODE_FAILURE_PROBABILITY       = 0.05
_SUBSTATION_FAILURE_PROBABILITY = 0.005
_TOTAL_HOURS_PER_YEAR           = 8760


class ArticleScenarioGenerator(Handler):
    """
    Args:
        n_scenarios      : number of scenarios K to generate (paper: 10–200)
        duration_profile : 'short', 'medium', or 'long' (Table 6)
        random_seed      : seed for reproducibility
    """

    def __init__(
        self,
        n_scenarios: int = 20,
        duration_profile: str = "medium",
        random_seed: int = 42,
    ):
        super().__init__()
        self.n_scenarios = n_scenarios
        self.duration_profile = duration_profile
        self.random_seed = random_seed

    def handle(self, context: dict) -> dict:
        rng = np.random.default_rng(self.random_seed)
        graph = context["graph"]

        context["scenarios"] = self._generate_scenarios(graph, rng)

        return self.pass_to_next(context)

    def _generate_scenarios(
        self,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> list[dict]:
        scenarios = []
        edges = list(graph.edges())
        nodes = list(graph.nodes())
        root_nodes = {
            node for node, attributes in graph.nodes(data=True)
            if attributes.get("is_root", False)
        }

        duration_values = list(_DURATION_DISTRIBUTIONS[self.duration_profile].keys())
        duration_weights = list(_DURATION_DISTRIBUTIONS[self.duration_profile].values())

        while len(scenarios) < self.n_scenarios:
            scenario = self._draw_scenario(
                edges, nodes, root_nodes,
                duration_values, duration_weights,
                graph, rng,
            )
            if scenario is not None:
                scenarios.append(scenario)

        return scenarios

    def _draw_scenario(
        self,
        edges: list,
        nodes: list,
        root_nodes: set,
        duration_values: list,
        duration_weights: list,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> dict | None:
        duration = int(rng.choice(duration_values, p=duration_weights))

        line_outages = {
            (u, v): bool(rng.random() < _LINE_FAILURE_PROBABILITY)
            for u, v in edges
        }

        if not any(line_outages.values()):
            return None

        node_outages = {
            node: bool(
                rng.random() < (
                    _SUBSTATION_FAILURE_PROBABILITY
                    if node in root_nodes
                    else _NODE_FAILURE_PROBABILITY
                )
            )
            for node in nodes
        }

        starting_hour = int(rng.integers(0, _TOTAL_HOURS_PER_YEAR))

        node_energy_kWh = self._integrate_energy(
            nodes, graph, duration, rng
        )

        return {
            "duration":       duration,
            "starting_hour":  starting_hour,
            "line_outages":   line_outages,
            "node_outages":   node_outages,
            "node_energy_kWh": node_energy_kWh,
        }

    def _integrate_energy(
        self,
        nodes: list,
        graph: nx.Graph,
        duration: int,
        rng: np.random.Generator,
    ) -> dict:
        """
        Energy Mode (Mode E) temporal integration.

        E_{i,s} = D_{i,base} × Σ_{t=1}^{T_s} ξ^D_{i,t}
        where ξ^D_{i,t} ~ Normal(1.0, 0.1) is the demand variation factor.
        Result is in kWh (base demand in kW × duration factor).
        """
        node_energy = {}
        for node in nodes:
            base_demand_kw = graph.nodes[node].get("demand_kw", 0.0)
            demand_factors = rng.normal(1.0, 0.1, size=duration)
            demand_factors = np.clip(demand_factors, 0.0, None)
            node_energy[node] = float(base_demand_kw * demand_factors.sum())
        return node_energy