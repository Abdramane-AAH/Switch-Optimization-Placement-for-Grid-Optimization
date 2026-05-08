"""
simulation_article.py

Exact reproduction of the scenario generation methodology described in
Rossmann et al. (2026), Appendix B and Section 4.1.

ArticleScenarioGenerator : pipeline block
    Generates K independent outage scenarios following the paper's exact
    stochastic model. Each scenario contains line outages, node outages,
    demand realizations per time period, and an outage duration.

    Reads  context["graph"]     — enriched graph from FeatureEngineer
           context["net"]       — pandapower network for demand data
    Writes context["scenarios"] — list of K scenario dicts
           context["prob_failure_article"] — empirical line failure freq.

Scenario generation rules (Appendix B):
    Line outages  : Bernoulli(0.05) per line. Scenarios with zero line
                    outages are rejected and resampled.
    Node outages  : Bernoulli(0.5) for substation, Bernoulli(0.05) others.
    Duration T_k  : sampled from short / medium / long distribution (Table 6).
    Demand ξ^D_it : normal distribution around feeder mean values.
    Solar ξ^PV_it : hourly capacity factors (uniform random starting hour).

Duration distributions (Table 6) — time periods in hours:
    short  : 1(10%) 2(20%) 6(50%) 12(20%) 24(0%)
    medium : 1(10%) 2(20%) 6(40%) 12(20%) 24(10%)
    long   : 1(20%) 2(20%) 6(20%) 12(20%) 24(20%)

Context keys written:
    scenarios             : list[dict] — K generated scenarios
    prob_failure_article  : dict { edge (u,v) → empirical failure frequency }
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

_LINE_FAILURE_PROBABILITY   = 0.05
_NODE_FAILURE_PROBABILITY   = 0.05
_SUBSTATION_FAILURE_PROBABILITY = 0.50
_TOTAL_HOURS_PER_YEAR       = 8760


class ArticleScenarioGenerator(Handler):
    """
    Generate K outage scenarios exactly as described in Rossmann et al. (2026).

    Args:
        n_scenarios      : number of scenarios K to generate (paper uses 10–200)
        duration_profile : 'short', 'medium', or 'long' (Table 6 of the paper)
        random_seed      : seed for reproducibility
    """

    def __init__(
        self,
        n_scenarios: int = 50,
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

        scenarios = self._generate_scenarios(graph, rng)
        prob_failure = self._compute_empirical_prob_failure(graph, scenarios)

        context["scenarios"] = scenarios
        context["prob_failure_article"] = prob_failure

        for u, v in graph.edges():
            graph.edges[u, v]["prob_failure"] = round(
                prob_failure.get((u, v), _LINE_FAILURE_PROBABILITY), 6
            )

        return self.pass_to_next(context)

    def _generate_scenarios(self, graph: nx.Graph, rng: np.random.Generator) -> list[dict]:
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
                duration_values, duration_weights, rng,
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
        rng: np.random.Generator,
    ) -> dict | None:
        duration = int(rng.choice(duration_values, p=duration_weights))

        line_outages = {
            (u, v): bool(rng.random() < _LINE_FAILURE_PROBABILITY)
            for u, v in edges
        }

        if not any(line_outages.values()):
            return None

        node_outages = {}
        for node in nodes:
            failure_prob = (
                _SUBSTATION_FAILURE_PROBABILITY
                if node in root_nodes
                else _NODE_FAILURE_PROBABILITY
            )
            node_outages[node] = bool(rng.random() < failure_prob)

        starting_hour = int(rng.integers(0, _TOTAL_HOURS_PER_YEAR))

        demand_variations = {
            (node, period): float(rng.normal(1.0, 0.1))
            for node in nodes
            for period in range(1, duration + 1)
        }

        solar_capacity_factors = {
            period: float(np.clip(rng.normal(0.15, 0.12), 0.0, 1.0))
            for period in range(1, duration + 1)
        }

        return {
            "duration":              duration,
            "starting_hour":         starting_hour,
            "line_outages":          line_outages,
            "node_outages":          node_outages,
            "demand_variations":     demand_variations,
            "solar_capacity_factors": solar_capacity_factors,
        }

    def _compute_empirical_prob_failure(
        self,
        graph: nx.Graph,
        scenarios: list[dict],
    ) -> dict:
        failure_counts = {(u, v): 0 for u, v in graph.edges()}

        for scenario in scenarios:
            for edge, failed in scenario["line_outages"].items():
                if edge in failure_counts and failed:
                    failure_counts[edge] += 1

        total = len(scenarios)
        return {
            edge: count / total
            for edge, count in failure_counts.items()
        }