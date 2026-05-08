"""
features.py

Responsible for enriching the network graph with investment-related
features required by the two-stage stochastic optimization model
described in Rossmann et al. (2026).

FeatureEngineer : single pipeline block
    Reads  context["graph"] — remapped graph from IndexMapper
    Writes context["graph"] — graph enriched with W_i and candidate flags

    Node attributes added:
        cost_Wi          : float — financial criticality weight (0.0 → 1.0)
                           Used as W_i in the paper's objective function (Eq. 1).
                           Computed from normalized demand by default.
                           Easily overridable via node_priorities dict.

        is_bat_candidate : int (0 or 1) — battery installation eligibility
        is_gen_candidate : int (0 or 1) — generator installation eligibility
                           Both are derived from a combined score of demand
                           and topological degree. Top-k% nodes are selected.

    Edge attributes added:
        is_switch_candidate : int — always 1 as a default placeholder.
                              The Julia optimizer's Tmax heuristic will
                              overwrite this column dynamically.

POC design — easily extensible:
    To plug in real client priorities, pass a node_priorities dict:
        { node_id: priority_score (float 0→1) }
    This overrides the demand-based W_i computation entirely.
    To change the candidate selection ratio, adjust bat_ratio / gen_ratio
    in the constructor (default: top 20% for both).

Context keys read  : graph
Context keys written: graph (enriched in-place)
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from base_handler import Handler


class FeatureEngineer(Handler):
    """
    Enrich the graph with W_i weights and battery/generator candidate flags.
    Args:
        node_priorities : optional dict { node_id → priority score (0.0→1.0) }
                          If provided, overrides demand-based W_i computation.
                          Designed to accept future client input directly.
        bat_ratio       : fraction of nodes selected as battery candidates (default 0.2)
        gen_ratio       : fraction of nodes selected as generator candidates (default 0.2)
    """

    def __init__(
        self,
        node_priorities: dict[int, float] | None = None,
        bat_ratio: float = 0.2,
        gen_ratio: float = 0.2,
    ):
        super().__init__()
        self.node_priorities = node_priorities
        self.bat_ratio = bat_ratio
        self.gen_ratio = gen_ratio

    def handle(self, context: dict) -> dict:
        graph = context["graph"]

        self._compute_node_weights(graph)
        self._identify_candidates(graph)
        self._flag_switch_candidates(graph)

        return self.pass_to_next(context)

    def _compute_node_weights(self, graph: nx.Graph) -> None:
        """
        Assign cost_Wi to every node.

        Default: normalize demand_kw across all nodes to [0.0, 1.0].
        The root node (substation) always gets W_i = 0.0 since it is
        not a load-serving node — losing it is modeled separately.

        If node_priorities is provided, those scores are used directly
        after clamping to [0.0, 1.0], ignoring demand entirely.
        This is the extension point for real client input.
        """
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
        """
        Identify battery and generator candidate nodes.

        Combined score = 0.5 * normalized_demand + 0.5 * normalized_degree.

        Demand captures how much load a node serves (high demand → high
        benefit from local storage or generation during outage).
        Degree captures topological centrality (high degree → installing
        a resource here can serve more neighbouring nodes).

        Root node is excluded from candidacy since the substation already
        acts as the primary injection point.

        Top bat_ratio% and gen_ratio% nodes by combined score are flagged.
        All other nodes receive 0.
        """
        non_root_nodes = [
            node for node, attributes in graph.nodes(data=True)
            if not attributes.get("is_root", False)
        ]

        if not non_root_nodes:
            for node in graph.nodes():
                graph.nodes[node]["is_bat_candidate"] = 0
                graph.nodes[node]["is_gen_candidate"] = 0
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

        sorted_indices = np.argsort(combined_scores)[::-1]
        bat_candidates = set(non_root_nodes[i] for i in sorted_indices[:n_bat])
        gen_candidates = set(non_root_nodes[i] for i in sorted_indices[:n_gen])

        for node in graph.nodes():
            graph.nodes[node]["is_bat_candidate"] = 1 if node in bat_candidates else 0
            graph.nodes[node]["is_gen_candidate"] = 1 if node in gen_candidates else 0

        graph.nodes[
            next(n for n, a in graph.nodes(data=True) if a.get("is_root"))
        ]["is_bat_candidate"] = 0
        graph.nodes[
            next(n for n, a in graph.nodes(data=True) if a.get("is_root"))
        ]["is_gen_candidate"] = 0

    def _flag_switch_candidates(self, graph: nx.Graph) -> None:
        """
        Mark all edges as switch candidates (is_switch_candidate = 1).

        This is a placeholder default for the POC phase. The Julia
        optimizer's Tmax heuristic will overwrite this column dynamically
        based on its own investment logic, as agreed with the Julia team.
        """
        for u, v in graph.edges():
            graph.edges[u, v]["is_switch_candidate"] = 1

    @staticmethod
    def _normalize(array: np.ndarray) -> np.ndarray:
        min_val = array.min()
        max_val = array.max()
        if max_val == min_val:
            return np.zeros_like(array, dtype=float)
        return (array - min_val) / (max_val - min_val)