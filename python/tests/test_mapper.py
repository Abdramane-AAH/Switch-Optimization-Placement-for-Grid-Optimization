"""
test_mapper.py

Critical tests for mapper.py focusing on physical correctness,
Julia compatibility and determinism guarantees.
"""

import unittest

import networkx as nx
from mapper import IndexMapper
from loader import IEEELoader
from pipeline import Pipeline

def _build_sparse_graph() -> nx.Graph:
    """Graph with non-contiguous node IDs to stress-test remapping."""
    graph = nx.Graph()
    graph.add_node(0, name="Bus_0", demand_kw=0.0, is_root=True)
    graph.add_node(7, name="Bus_7", demand_kw=150.0, is_root=False)
    graph.add_node(42, name="Bus_42", demand_kw=200.0, is_root=False)
    graph.add_node(999, name="Bus_999", demand_kw=100.0, is_root=False)
    graph.add_edge(0,  7, line_id=0, name="Line_0_7", length_km=0.5)
    graph.add_edge(7, 42, line_id=1, name="Line_7_42", length_km=0.3)
    graph.add_edge(42, 999, line_id=2, name="Line_42_999", length_km=0.4)
    return graph


def _run_mapper(graph: nx.Graph) -> dict:
    pipeline = Pipeline().add(IndexMapper())
    return pipeline.run(context={"graph": graph})


class TestIndexMapper(unittest.TestCase):

    def test_node_ids_are_strictly_contiguous_from_1_to_N(self):
        """
        After remapping, node IDs must be exactly {1, 2, ..., N}.
        This is the hard contract required by Julia's SimpleGraph(N).
        Any gap or zero-index will cause index errors on the Julia side.
        """
        graph = _build_sparse_graph()
        context = _run_mapper(graph)
        remapped_graph = context["graph"]

        node_ids = set(remapped_graph.nodes())
        expected = set(range(1, graph.number_of_nodes() + 1))

        self.assertEqual(node_ids, expected)

    def test_all_node_attributes_preserved_including_original_id(self):
        """
        Every node attribute from the original graph (demand_kw, name,
        is_root) must survive remapping. Additionally, original_id must
        be added so the source data stays traceable.
        """
        graph = _build_sparse_graph()
        context = _run_mapper(graph)
        remapped_graph = context["graph"]

        original_demands = {
            attributes["name"]: attributes["demand_kw"]
            for _, attributes in graph.nodes(data=True)
        }

        for _, attributes in remapped_graph.nodes(data=True):
            self.assertIn("demand_kw", attributes)
            self.assertIn("name", attributes)
            self.assertIn("is_root", attributes)
            self.assertIn("original_id", attributes)
            self.assertAlmostEqual(
                attributes["demand_kw"],
                original_demands[attributes["name"]],
                places=4,
            )

    def test_root_node_preserved_after_remapping(self):
        """
        Exactly one node must carry is_root=True after remapping.
        The substation identity must never be lost during index translation.
        """
        graph = _build_sparse_graph()
        context = _run_mapper(graph)
        remapped_graph = context["graph"]

        root_nodes = [
            node for node, attributes in remapped_graph.nodes(data=True)
            if attributes.get("is_root") is True
        ]

        self.assertEqual(len(root_nodes), 1)
        self.assertEqual(remapped_graph.nodes[root_nodes[0]]["name"], "Bus_0")

    def test_all_edge_attributes_preserved(self):
        """
        Edge attributes (line_id, name, length_km) must be fully preserved
        after remapping. The Julia solver reads these attributes directly.
        """
        graph = _build_sparse_graph()
        context = _run_mapper(graph)
        remapped_graph = context["graph"]

        self.assertEqual(
            remapped_graph.number_of_edges(),
            graph.number_of_edges(),
        )

        for _, _, attributes in remapped_graph.edges(data=True):
            self.assertIn("line_id", attributes)
            self.assertIn("name", attributes)
            self.assertIn("length_km", attributes)

    def test_mapping_and_reverse_mapping_are_consistent(self):
        """
        index_mapping and reverse_mapping must be exact inverses of each other.
        Every original ID must round-trip back to itself through both mappings.
        """
        graph = _build_sparse_graph()
        context = _run_mapper(graph)

        index_mapping = context["index_mapping"]
        reverse_mapping = context["reverse_mapping"]

        for original_id, new_id in index_mapping.items():
            self.assertEqual(reverse_mapping[new_id], original_id)

        self.assertEqual(len(index_mapping), len(reverse_mapping))

    def test_mapping_is_deterministic(self):
        """
        Running the mapper twice on the same graph must produce identical
        mappings. Non-determinism would break reproducibility across runs.
        """
        graph = _build_sparse_graph()
        context_first = _run_mapper(graph)
        context_second = _run_mapper(graph)

        self.assertEqual(
            context_first["index_mapping"],
            context_second["index_mapping"],
        )

    def test_end_to_end_ieee13_remapping(self):
        """
        After IEEELoader + IndexMapper on IEEE 13-bus, node IDs must be
        1 to 14, graph structure and connectivity are preserved, and
        original pandapower bus IDs are no longer present as node keys.
        """
        context = (
            Pipeline()
            .add(IEEELoader("ieee13"))
            .add(IndexMapper())
            .run()
        )
        graph = context["graph"]
        node_ids = set(graph.nodes())
        self.assertEqual(node_ids, set(range(1, 15)))
        self.assertTrue(nx.is_connected(graph))
        self.assertEqual(graph.number_of_edges(), 13)

        root_nodes = [
            node for node, attr in graph.nodes(data=True)
            if attr.get("is_root") is True
        ]
        self.assertEqual(len(root_nodes), 1)

        for node, attributes in graph.nodes(data=True):
            self.assertIn("original_id", attributes)
            self.assertIn("demand_kw", attributes)


if __name__ == "__main__":
    unittest.main(verbosity=2)