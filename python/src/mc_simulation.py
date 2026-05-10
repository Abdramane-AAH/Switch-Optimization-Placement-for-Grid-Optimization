"""
simulation_mtbf.py

MTBF-based (Mean Time Between Failures) Monte Carlo scenario generator.
Replaces the weather-based simulation for the POC phase.

MTBFScenarioGenerator : pipeline block
    Generates K independent failure scenarios based on mechanical reliability
    (MTBF) rather than correlated meteorological events. Each component
    fails independently following a Bernoulli draw calibrated on industrial
    MTBF standards. This eliminates spatial correlation issues that would
    produce statistically invalid results with a basic Python script.

    IMPORTANT — CRN Architecture:
    This block does NOT inject prob_failure into the graph object.
    All stochastic data lives exclusively in context["scenarios"].

    Reads  context["graph"]     — enriched graph from FeatureEngineer
    Writes context["scenarios"] — list of K scenario dicts

MTBF parameters (industrial defaults, non-contestable by clients):
    Lines    : p_failure = 0.05 × length_km (length-scaled Bernoulli)
               Longer cables accumulate more mechanical stress per year.
    Nodes    : p_failure = 0.01 (standard equipment MTBF)
               Root (substation) : p_failure = 0.005 (higher maintenance)

Independence property:
    Unlike storm simulations, MTBF failures are strictly independent events.
    A failing cable does not affect the probability of any other component.
    This allows simple Bernoulli draws without spatial covariance modeling.

Energy integration (Mode E) — identical to ArticleScenarioGenerator:
    E_{i,s} = D_{i,base} × T_s × variation_factor
    Single energy value per node per scenario, no temporal series.

Context keys written:
    scenarios : list[dict] with keys:
        line_outages    : dict { (u,v) → bool }
        node_outages    : dict { node → bool }
        node_energy_kWh : dict { node → float }
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from base_handler import Handler


_DEFAULT_LINE_FAILURE_RATE      = 0.05
_DEFAULT_NODE_FAILURE_PROB      = 0.01
_DEFAULT_SUBSTATION_FAILURE_PROB = 0.005
_DEFAULT_SCENARIO_DURATION_H    = 6


class MTBFScenarioGenerator(Handler):
    """
    Args:
        n_scenarios          : number of independent scenarios to generate
        line_failure_rate    : failure probability per km of line
        node_failure_prob    : failure probability for standard nodes
        substation_failure_prob : failure probability for root node
        scenario_duration_h  : fixed outage duration in hours for energy integration
        random_seed          : seed for reproducibility
    """

    def __init__(
        self,
        n_scenarios: int = 200,
        line_failure_rate: float = _DEFAULT_LINE_FAILURE_RATE,
        node_failure_prob: float = _DEFAULT_NODE_FAILURE_PROB,
        substation_failure_prob: float = _DEFAULT_SUBSTATION_FAILURE_PROB,
        scenario_duration_h: int = _DEFAULT_SCENARIO_DURATION_H,
        random_seed: int = 42,
    ):
        super().__init__()
        self.n_scenarios = n_scenarios
        self.line_failure_rate = line_failure_rate
        self.node_failure_prob = node_failure_prob
        self.substation_failure_prob = substation_failure_prob
        self.scenario_duration_h = scenario_duration_h
        self.random_seed = random_seed

    def handle(self, context: dict) -> dict:
        rng = np.random.default_rng(self.random_seed)
        graph = context["graph"]

        line_failure_probs = self._compute_line_failure_probs(graph)
        context["scenarios"] = self._generate_scenarios(
            graph, line_failure_probs, rng
        )

        return self.pass_to_next(context)

    def _compute_line_failure_probs(self, graph: nx.Graph) -> dict:
        """
        Compute per-edge failure probability scaled by line length.

        p_line = min(failure_rate × length_km, 1.0)
        This reflects the physical reality that longer lines have more
        exposure to mechanical stress (wind, vibration, temperature cycles).
        """
        failure_probs = {}
        for u, v, attributes in graph.edges(data=True):
            length = float(attributes.get("length_km", 1.0))
            probability = min(self.line_failure_rate * length, 1.0)
            failure_probs[(u, v)] = probability
        return failure_probs

    def _generate_scenarios(
            self,
            graph: nx.Graph,
            line_failure_probs: dict,
            rng: np.random.Generator,
        ) -> list[dict]:
            scenarios = []
            edges = list(graph.edges())
            nodes = list(graph.nodes())
            root_nodes = {
                node for node, attributes in graph.nodes(data=True)
                if attributes.get("is_root", False)
            }

            while len(scenarios) < self.n_scenarios:
                scenario = self._draw_scenario(
                    edges, nodes, root_nodes,
                    line_failure_probs, graph, rng,
                )
                if scenario is not None:
                    scenarios.append(scenario)

            return scenarios

    def _draw_scenario(
        self,
        edges: list,
        nodes: list,
        root_nodes: set,
        line_failure_probs: dict,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> dict | None:
        line_outages = {
            (u, v): bool(rng.random() < line_failure_probs.get((u, v), self.line_failure_rate))
            for u, v in edges
        }

        if not any(line_outages.values()):
            return None

        node_outages = {
            node: bool(
                rng.random() < (
                    self.substation_failure_prob
                    if node in root_nodes
                    else self.node_failure_prob
                )
            )
            for node in nodes
        }

        node_energy_kWh = self._integrate_energy(nodes, graph, rng)

        return {
            "line_outages":    line_outages,
            "node_outages":    node_outages,
            "node_energy_kWh": node_energy_kWh,
        }

    def _integrate_energy(
        self,
        nodes: list,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> dict:
        """
        Energy Mode (Mode E) integration.

        E_{i,s} = D_{i,base} × T_s × ξ^D
        where ξ^D ~ Normal(1.0, 0.1) is a scalar demand variation factor.
        Result is in kWh.
        """
        node_energy = {}
        for node in nodes:
            base_demand_kw = graph.nodes[node].get("demand_kw", 0.0)
            variation_factor = float(np.clip(rng.normal(1.0, 0.1), 0.0, None))
            node_energy[node] = float(
                base_demand_kw * self.scenario_duration_h * variation_factor
            )
        return node_energy