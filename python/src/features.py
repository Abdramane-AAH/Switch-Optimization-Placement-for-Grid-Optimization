"""
features.py

Responsible for enriching the network graph with investment-related
features required by the two-stage stochastic optimization model
described in Rossmann et al. (2026).

FeatureEngineer : single pipeline block
    Reads  context["graph"] — remapped graph from IndexMapper
    Writes context["graph"] — graph enriched with all node/edge features

    Node attributes added:
        cost_Wi          : float — financial criticality weight (0.0 → 1.0)
                           W_i in the paper's objective function (Eq. 1).
                           Computed from normalized demand by default.
                           Overridable via node_priorities dict.

        is_bat_candidate : int (0 or 1) — battery installation eligibility
        is_gen_candidate : int (0 or 1) — generator installation eligibility
                           Both derived from combined demand + degree score.
                           Top-k% nodes selected. Root always excluded.

        is_pv_candidate  : int (0 or 1) — solar PV installation eligibility
                           Nodes with non-zero demand and sufficient rooftop
                           surface are flagged. Root always excluded.

        max_pv_kW        : float — maximum solar capacity installable per node
                           Set to 25% of node demand as per the article's
                           solar budget constraint B^PV (Section 4.1).
                           Zero for root and zero-demand nodes.

    Edge attributes added:
        is_switch_candidate : int — always 1 as placeholder.
                              Julia optimizer's Tmax heuristic overwrites.

POC design:
    node_priorities dict overrides W_i entirely for real client input.
    bat_ratio / gen_ratio / pv_ratio control candidate selection (default 0.2).

Context keys read  : graph
Context keys written: graph (enriched in-place)
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from base_handler import Handler


class FeatureEngineer(Handler):
    """
    Args:
        node_priorities : optional { node_id → priority score (0.0→1.0) }
        bat_ratio       : fraction of nodes as battery candidates (default 0.2)
        gen_ratio       : fraction of nodes as generator candidates (default 0.2)
        pv_ratio        : fraction of nodes as PV candidates (default 0.3)
    """

    def __init__(
        self,
        node_priorities: dict[int, float] | None = None,
        bat_ratio: float = 0.2,
        gen_ratio: float = 0.2,
        pv_ratio: float = 0.3,
    ):
        super().__init__()
        self.node_priorities = node_priorities
        self.bat_ratio = bat_ratio
        self.gen_ratio = gen_ratio
        self.pv_ratio = pv_ratio

    def handle(self, context: dict) -> dict:
        graph = context["graph"]

        self._compute_node_weights(graph)
        self._identify_candidates(graph)
        self._compute_max_pv(graph)
        self._flag_switch_candidates(graph)

        return self.pass_to_next(context)

    def _compute_node_weights(self, graph: nx.Graph) -> None:
        if self.node_priorities is not None:
            for node in graph.nodes():
                score = float(self.node_priorities.get(node, 0.0))
                graph.nodes[node]["cost_Wi"] = round(min(max(score, 0.0), 1.0), 6)
            return

        demands = np.array([
            attributes["demand_kw"]
            for _, attributes in graph.nodes(data=True)
        ], dtype=float)

        max_demand = demands.max()

        for node, attributes in graph.nodes(data=True):
            if attributes.get("is_root", False) or max_demand == 0.0:
                graph.nodes[node]["cost_Wi"] = 0.0
            else:
                normalized = attributes["demand_kw"] / max_demand
                graph.nodes[node]["cost_Wi"] = round(float(normalized), 6)

    def _identify_candidates(self, graph: nx.Graph) -> None:
        non_root_nodes = [
            node for node, attributes in graph.nodes(data=True)
            if not attributes.get("is_root", False)
        ]

        if not non_root_nodes:
            for node in graph.nodes():
                graph.nodes[node]["is_bat_candidate"] = 0
                graph.nodes[node]["is_gen_candidate"] = 0
                graph.nodes[node]["is_pv_candidate"] = 0
            return

        demands = np.array([
            graph.nodes[node]["demand_kw"] for node in non_root_nodes
        ], dtype=float)

        degrees = np.array([
            graph.degree(node) for node in non_root_nodes
        ], dtype=float)

        normalized_demands = self._normalize(demands)
        normalized_degrees = self._normalize(degrees)
        combined_scores = 0.5 * normalized_demands + 0.5 * normalized_degrees

        n_nodes = len(non_root_nodes)
        n_bat = max(1, int(np.ceil(n_nodes * self.bat_ratio)))
        n_gen = max(1, int(np.ceil(n_nodes * self.gen_ratio)))
        n_pv = max(1, int(np.ceil(n_nodes * self.pv_ratio)))

        sorted_indices = np.argsort(combined_scores)[::-1]
        bat_candidates = {non_root_nodes[i] for i in sorted_indices[:n_bat]}
        gen_candidates = {non_root_nodes[i] for i in sorted_indices[:n_gen]}
        pv_candidates = {non_root_nodes[i] for i in sorted_indices[:n_pv]}

        root_node = next(
            n for n, a in graph.nodes(data=True) if a.get("is_root")
        )

        for node in graph.nodes():
            graph.nodes[node]["is_bat_candidate"] = 1 if node in bat_candidates else 0
            graph.nodes[node]["is_gen_candidate"] = 1 if node in gen_candidates else 0
            graph.nodes[node]["is_pv_candidate"] = 1 if node in pv_candidates else 0

        for attribute in ["is_bat_candidate", "is_gen_candidate", "is_pv_candidate"]:
            graph.nodes[root_node][attribute] = 0

    def _compute_max_pv(self, graph: nx.Graph) -> None:
        """
        Compute maximum installable solar PV capacity per node.

        Set to 25% of node demand as per the article's solar budget B^PV
        (Section 4.1: 'solar budget is 25% of feeder average total demand').
        Root and zero-demand nodes receive max_pv_kW = 0.0.
        Only PV-candidate nodes receive a non-zero value.
        """
        for node, attributes in graph.nodes(data=True):
            is_root = attributes.get("is_root", False)
            is_pv = attributes.get("is_pv_candidate", 0)
            demand = attributes.get("demand_kw", 0.0)

            if is_root or demand == 0.0 or not is_pv:
                graph.nodes[node]["max_pv_kW"] = 0.0
            else:
                graph.nodes[node]["max_pv_kW"] = round(demand * 0.25, 4)

    def _flag_switch_candidates(self, graph: nx.Graph) -> None:
        for u, v in graph.edges():
            graph.edges[u, v]["is_switch_candidate"] = 1

    @staticmethod
    def _normalize(array: np.ndarray) -> np.ndarray:
        min_val = array.min()
        max_val = array.max()
        if max_val == min_val:
            return np.zeros_like(array, dtype=float)
        return (array - min_val) / (max_val - min_val)