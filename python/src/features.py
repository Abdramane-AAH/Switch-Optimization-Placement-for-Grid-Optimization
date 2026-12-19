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
        is_pv_candidate  : int (0 or 1) — solar PV installation eligibility
                           All set to 1 (except root) to let the Julia optimizer
                           decide the optimal placement.

    Edge attributes added:
        is_switch_candidate : int — always 1 as a default placeholder.
                              The Julia optimizer's Tmax heuristic will
                              overwrite this column dynamically.

Context keys read  : graph
Context keys written: graph (enriched in-place)
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from base_handler import Handler


class FeatureEngineer(Handler):
    """
    Enrich the graph with W_i weights and candidate flags.
    Args:
        node_priorities : optional dict { node_id → priority score (0.0→1.0) }
                          If provided, overrides demand-based W_i computation.
    """

    def __init__(
        self,
        node_priorities: dict[int, float] | None = None,
    ):
        super().__init__()
        self.node_priorities = node_priorities

    def handle(self, context: dict) -> dict:
        graph = context["graph"]

        self._compute_node_weights(graph)
        self._flag_all_candidates(graph)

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

        max_demand = demands.max() if len(demands) > 0 else 0.0

        for node, attributes in graph.nodes(data=True):
            if attributes.get("is_root", False) or max_demand == 0.0:
                graph.nodes[node]["cost_Wi"] = 0.0
            else:
                normalized = attributes["demand_kw"] / max_demand
                graph.nodes[node]["cost_Wi"] = round(float(normalized), 6)

    def _flag_all_candidates(self, graph: nx.Graph) -> None:
        """
        Mark all components as candidates (value = 1), except the root node.
        This leaves the actual investment decision entirely to the Julia optimizer.
        """
        for node, attributes in graph.nodes(data=True):
            if attributes.get("is_root", False):
                graph.nodes[node]["is_bat_candidate"] = 0
                graph.nodes[node]["is_gen_candidate"] = 0
                graph.nodes[node]["is_pv_candidate"]  = 0
            else:
                graph.nodes[node]["is_bat_candidate"] = 1
                graph.nodes[node]["is_gen_candidate"] = 1
                graph.nodes[node]["is_pv_candidate"]  = 1

        for u, v in graph.edges():
            graph.edges[u, v]["is_switch_candidate"] = 1