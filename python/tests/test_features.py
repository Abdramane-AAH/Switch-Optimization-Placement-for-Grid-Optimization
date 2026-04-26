"""
test_features.py

Critical tests for features.py focusing on physical correctness
of W_i calibration, candidate selection logic and edge flagging.
"""

import unittest
import networkx as nx
from features import FeatureEngineer
from loader import IEEELoader
from mapper import IndexMapper
from pipeline import Pipeline

def _build_test_graph() -> nx.Graph:
    """
    Simple connected graph with known topology for deterministic assertions.

        1 (root, demand=0)
        |
        2 (demand=100, degree=2)
       / \
      3   4
    (200) (50)
    """
    graph = nx.Graph()
    graph.add_node(1, name="Bus_1", demand_kw=0.0, is_root=True)
    graph.add_node(2, name="Bus_2", demand_kw=100.0, is_root=False)
    graph.add_node(3, name="Bus_3", demand_kw=200.0, is_root=False)
    graph.add_node(4, name="Bus_4", demand_kw=50.0, is_root=False)
    graph.add_edge(1, 2, line_id=0, name="L1", length_km=0.3)
    graph.add_edge(2, 3, line_id=1, name="L2", length_km=0.3)
    graph.add_edge(2, 4, line_id=2, name="L3", length_km=0.3)
    return graph


def _run(graph: nx.Graph, **kwargs) -> nx.Graph:
    context = Pipeline().add(FeatureEngineer(**kwargs)).run(
        context={"graph": graph}
    )
    return context["graph"]


class TestFeatureEngineer(unittest.TestCase):

    def test_all_nodes_receive_cost_wi_in_range(self):
        """
        Every node must have cost_Wi in [0.0, 1.0] after enrichment.
        The root node must always be 0.0 — it is not a load-serving node.
        """
        graph = _run(_build_test_graph())

        for node, attributes in graph.nodes(data=True):
            self.assertIn("cost_Wi", attributes)
            self.assertGreaterEqual(attributes["cost_Wi"], 0.0)
            self.assertLessEqual(attributes["cost_Wi"], 1.0)
            if attributes.get("is_root"):
                self.assertEqual(attributes["cost_Wi"], 0.0)

    def test_cost_wi_reflects_demand_ordering(self):
        """
        Without client priorities, W_i must be monotonically consistent
        with demand: the highest-demand node gets W_i = 1.0 and
        demand ordering is preserved across all non-root nodes.
        """
        graph = _run(_build_test_graph())

        node_3_wi = graph.nodes[3]["cost_Wi"]
        node_2_wi = graph.nodes[2]["cost_Wi"]
        node_4_wi = graph.nodes[4]["cost_Wi"]

        self.assertAlmostEqual(node_3_wi, 1.0, places=4)
        self.assertGreater(node_2_wi, node_4_wi)
        self.assertGreater(node_3_wi, node_2_wi)

    def test_client_priorities_override_demand_based_wi(self):
        """
        When node_priorities is provided, those scores must be used
        directly as W_i regardless of demand values.
        This is the extension point for real client input.
        """
        priorities = {1: 0.0, 2: 0.9, 3: 0.3, 4: 0.6}
        graph = _run(_build_test_graph(), node_priorities=priorities)

        self.assertAlmostEqual(graph.nodes[2]["cost_Wi"], 0.9, places=4)
        self.assertAlmostEqual(graph.nodes[3]["cost_Wi"], 0.3, places=4)
        self.assertAlmostEqual(graph.nodes[4]["cost_Wi"], 0.6, places=4)

    def test_root_node_never_a_candidate(self):
        """
        The root node (substation) must never be flagged as a battery
        or generator candidate regardless of its degree or any scoring.
        """
        graph = _run(_build_test_graph())

        root_node = next(
            node for node, attr in graph.nodes(data=True)
            if attr.get("is_root")
        )
        self.assertEqual(graph.nodes[root_node]["is_bat_candidate"], 0)
        self.assertEqual(graph.nodes[root_node]["is_gen_candidate"], 0)

    def test_candidate_selection_uses_combined_demand_and_degree(self):
        """
        With bat_ratio=1.0, all non-root nodes are candidates.
        With bat_ratio close to 0, only the top-scoring node is selected.
        Node 3 has highest demand (200 kW) and node 2 has highest degree (3)
        so both should appear as candidates when ratio allows it.
        """
        graph_all = _run(_build_test_graph(), bat_ratio=1.0, gen_ratio=1.0)
        non_root_nodes = [
            node for node, attr in graph_all.nodes(data=True)
            if not attr.get("is_root")
        ]
        for node in non_root_nodes:
            self.assertEqual(graph_all.nodes[node]["is_bat_candidate"], 1)
            self.assertEqual(graph_all.nodes[node]["is_gen_candidate"], 1)

        graph_top1 = _run(_build_test_graph(), bat_ratio=0.01, gen_ratio=0.01)
        bat_candidates = [
            node for node, attr in graph_top1.nodes(data=True)
            if attr["is_bat_candidate"] == 1
        ]
        self.assertEqual(len(bat_candidates), 1)

    def test_all_edges_flagged_as_switch_candidates(self):
        """
        All edges must have is_switch_candidate=1 as a placeholder
        for the Julia optimizer's Tmax heuristic to overwrite later.
        """
        graph = _run(_build_test_graph())

        for u, v, attributes in graph.edges(data=True):
            self.assertIn("is_switch_candidate", attributes)
            self.assertEqual(attributes["is_switch_candidate"], 1)

    def test_end_to_end_ieee13_feature_enrichment(self):
        """
        Full pipeline IEEELoader → IndexMapper → FeatureEngineer on
        IEEE 13-bus must produce valid W_i for all nodes, exactly one
        root with W_i=0 and is_bat_candidate=0, and all edges flagged.
        """
        context = (
            Pipeline()
            .add(IEEELoader("ieee13"))
            .add(IndexMapper())
            .add(FeatureEngineer())
            .run()
        )
        graph = context["graph"]

        for node, attributes in graph.nodes(data=True):
            self.assertIn("cost_Wi", attributes)
            self.assertIn("is_bat_candidate", attributes)
            self.assertIn("is_gen_candidate", attributes)
            self.assertGreaterEqual(attributes["cost_Wi"], 0.0)
            self.assertLessEqual(attributes["cost_Wi"], 1.0)
            self.assertIn(attributes["is_bat_candidate"], [0, 1])
            self.assertIn(attributes["is_gen_candidate"], [0, 1])

        root_nodes = [
            node for node, attr in graph.nodes(data=True)
            if attr.get("is_root")
        ]
        self.assertEqual(len(root_nodes), 1)
        self.assertEqual(graph.nodes[root_nodes[0]]["cost_Wi"], 0.0)
        self.assertEqual(graph.nodes[root_nodes[0]]["is_bat_candidate"], 0)

        for _, _, attributes in graph.edges(data=True):
            self.assertEqual(attributes["is_switch_candidate"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)