"""
test_loader.py

10 essential tests for loader.py covering all source types,
physical correctness guarantees and core pipeline behavior.

Physical correctness tests (added after TDD review from colleague):
    - Root node (substation) identified with is_root=True
    - CSV demands on shared nodes are accumulated, not overwritten
    - Disconnected CSV graphs raise ValueError before reaching the solver
"""

import os
import json
import tempfile
import unittest

import networkx as nx
import pandapower as pp
import pandas as pd

from loader import (
    build_graph_from_pandapower,
    IEEELoader,
    CSVLoader,
    GeoJSONLoader,
)
from pipeline import Pipeline


# =============================================================================
# HELPERS
# =============================================================================

def _minimal_pandapower_net() -> pp.pandapowerNet:
    net = pp.create_empty_network()
    bus_a = pp.create_bus(net, vn_kv=4.16, name="Bus_A")
    bus_b = pp.create_bus(net, vn_kv=4.16, name="Bus_B")
    bus_c = pp.create_bus(net, vn_kv=4.16, name="Bus_C")
    pp.create_ext_grid(net, bus=bus_a, vm_pu=1.0)
    pp.create_line_from_parameters(
        net, from_bus=bus_a, to_bus=bus_b,
        length_km=0.5, r_ohm_per_km=0.3, x_ohm_per_km=0.1,
        c_nf_per_km=0, max_i_ka=1.0, name="Line_A_B",
    )
    pp.create_line_from_parameters(
        net, from_bus=bus_b, to_bus=bus_c,
        length_km=0.3, r_ohm_per_km=0.3, x_ohm_per_km=0.1,
        c_nf_per_km=0, max_i_ka=1.0, name="Line_B_C",
    )
    pp.create_load(net, bus=bus_b, p_mw=0.1, q_mvar=0.0, name="Load_B")
    pp.create_load(net, bus=bus_c, p_mw=0.2, q_mvar=0.0, name="Load_C")
    return net


def _write_temp_csv(rows: list[dict]) -> str:
    path = tempfile.mktemp(suffix=".csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_temp_geojson(features: list[dict]) -> str:
    path = tempfile.mktemp(suffix=".geojson")
    with open(path, "w") as file:
        json.dump({"type": "FeatureCollection", "features": features}, file)
    return path


def _make_geojson_feature(source_id, target_id, demand_kw, length_km) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
        "properties": {
            "source_id": source_id,
            "target_id": target_id,
            "demand_kw": demand_kw,
            "length_km": length_km,
        },
    }


# =============================================================================
# TESTS
# =============================================================================

class TestLoader(unittest.TestCase):

    def test_build_graph_structure_and_attributes(self):
        """
        build_graph_from_pandapower produces a graph whose node and edge
        counts match the pandapower network, demand_kw is correctly computed
        from MW to kW, and all required attributes are present on nodes and edges.
        """
        net = _minimal_pandapower_net()
        graph = build_graph_from_pandapower(net)

        self.assertEqual(graph.number_of_nodes(), len(net.bus))
        self.assertEqual(graph.number_of_edges(), len(net.line))

        for node, attributes in graph.nodes(data=True):
            self.assertIn("demand_kw", attributes)
            self.assertIn("name", attributes)
            self.assertIn("is_root", attributes)
            bus_loads = net.load[net.load.bus == node]
            expected = round(bus_loads["p_mw"].sum() * 1000.0, 4)
            self.assertAlmostEqual(attributes["demand_kw"], expected, places=4)

        for _, _, attributes in graph.edges(data=True):
            self.assertIn("length_km", attributes)
            self.assertIn("line_id", attributes)

    def test_build_graph_identifies_root_node(self):
        """
        The graph must identify the ext_grid bus (substation) with
        is_root=True. There must be exactly one root node and it must
        correspond to Bus_A which is the injection point of the network.
        """
        net = _minimal_pandapower_net()
        graph = build_graph_from_pandapower(net)

        root_nodes = [
            node for node, attributes in graph.nodes(data=True)
            if attributes.get("is_root") is True
        ]

        self.assertEqual(len(root_nodes), 1)
        self.assertEqual(graph.nodes[root_nodes[0]]["name"], "Bus_A")

    def test_build_graph_empty_network(self):
        """
        build_graph_from_pandapower on an empty pandapower network
        produces an empty graph with zero nodes and zero edges.
        """
        graph = build_graph_from_pandapower(pp.create_empty_network())
        self.assertEqual(graph.number_of_nodes(), 0)
        self.assertEqual(graph.number_of_edges(), 0)

    def test_ieee13_topology_strip_and_root(self):
        """
        IEEELoader('ieee13') produces exactly 14 nodes and 13 edges,
        the graph is connected, all DERs are stripped, Bus_650 is the
        root node, and load/junction nodes carry correct demand values.
        """
        context = Pipeline().add(IEEELoader("ieee13")).run()
        graph = context["graph"]
        net = context["net"]

        self.assertEqual(graph.number_of_nodes(), 14)
        self.assertEqual(graph.number_of_edges(), 13)
        self.assertTrue(nx.is_connected(graph))

        self.assertEqual(len(net.storage), 0)
        self.assertEqual(len(net.sgen), 0)
        self.assertEqual(len(net.switch), 0)

        root_nodes = [
            node for node, attr in graph.nodes(data=True)
            if attr.get("is_root") is True
        ]
        self.assertEqual(len(root_nodes), 1)
        self.assertEqual(graph.nodes[root_nodes[0]]["name"], "Bus_650")

        loaded_buses = {"Bus_634", "Bus_645", "Bus_646", "Bus_652",
                        "Bus_671", "Bus_675", "Bus_692", "Bus_611"}
        junction_buses = {"Bus_650", "Bus_rg60", "Bus_632", "Bus_680"}

        for node, attributes in graph.nodes(data=True):
            if attributes["name"] in loaded_buses:
                self.assertGreater(attributes["demand_kw"], 0.0)
            if attributes["name"] in junction_buses:
                self.assertEqual(attributes["demand_kw"], 0.0)

    def test_ieee13_source_type_metadata_and_name_normalization(self):
        """
        IEEELoader sets source_type to 'ieee13', metadata is consistent
        with the graph, and network_name accepts any case or whitespace.
        """
        context_clean = Pipeline().add(IEEELoader("ieee13")).run()
        context_messy = Pipeline().add(IEEELoader("  IEEE13  ")).run()

        self.assertEqual(context_clean["source_type"], "ieee13")
        self.assertEqual(
            context_clean["metadata"]["n_buses"],
            context_clean["graph"].number_of_nodes(),
        )
        self.assertEqual(
            context_clean["graph"].number_of_nodes(),
            context_messy["graph"].number_of_nodes(),
        )

    def test_ieee_dss_paths_and_unknown_network(self):
        """
        IEEE 34, 123 and 8500 are registered in _DSS_PATHS, ieee13
        is absent since it is built manually, and an unknown network
        name raises an exception immediately.
        """
        self.assertIn("ieee34", IEEELoader._DSS_PATHS)
        self.assertIn("ieee123", IEEELoader._DSS_PATHS)
        self.assertIn("ieee8500", IEEELoader._DSS_PATHS)
        self.assertNotIn("ieee13", IEEELoader._DSS_PATHS)

        with self.assertRaises(Exception):
            Pipeline().add(IEEELoader("ieee999")).run()

    def test_csv_loader_structure_demands_and_edges(self):
        """
        CSVLoader correctly builds node/edge counts, assigns demand_kw
        to target nodes, defaults source nodes to 0.0, and stores
        length_km on edges with consistent metadata.
        """
        rows = [
            {"source": 1, "target": 2, "demand_kw": 150.0, "length_km": 0.5},
            {"source": 2, "target": 3, "demand_kw": 250.0, "length_km": 0.3},
            {"source": 3, "target": 4, "demand_kw": 100.0, "length_km": 0.4},
        ]
        path = _write_temp_csv(rows)
        context = Pipeline().add(CSVLoader(path)).run()
        os.remove(path)

        graph = context["graph"]
        self.assertEqual(graph.number_of_nodes(), 4)
        self.assertEqual(graph.number_of_edges(), 3)
        self.assertEqual(context["source_type"], "csv")
        self.assertEqual(graph.nodes[1]["demand_kw"], 0.0)
        self.assertEqual(graph.nodes[2]["demand_kw"], 150.0)
        self.assertAlmostEqual(graph.edges[1, 2]["length_km"], 0.5)
        self.assertEqual(
            context["metadata"]["n_buses"],
            graph.number_of_nodes(),
        )

    def test_csv_loader_accumulates_demands_on_shared_nodes(self):
        """
        If a target node appears on multiple CSV rows, its demand_kw
        must be the sum of all contributions — never overwritten.
        This guarantees physical correctness for meshed client topologies.
        """
        rows = [
            {"source": 1, "target": 2, "demand_kw": 100.0, "length_km": 0.5},
            {"source": 3, "target": 2, "demand_kw": 50.0,  "length_km": 0.3},
        ]
        path = _write_temp_csv(rows)
        context = Pipeline().add(CSVLoader(path)).run()
        os.remove(path)

        self.assertEqual(context["graph"].nodes[2]["demand_kw"], 150.0)

    def test_csv_loader_raises_on_disconnected_graph(self):
        """
        A CSV containing isolated islands must raise ValueError immediately
        to protect the Julia solver from receiving an infeasible topology.
        """
        rows = [
            {"source": 1,  "target": 2,  "demand_kw": 100.0, "length_km": 0.5},
            {"source": 98, "target": 99, "demand_kw": 50.0,  "length_km": 0.3},
        ]
        path = _write_temp_csv(rows)

        with self.assertRaises(ValueError):
            Pipeline().add(CSVLoader(path)).run()

        os.remove(path)

    def test_geojson_loader_and_pipeline_behavior(self):
        """
        GeoJSONLoader parses features correctly, handles missing properties
        via fallback IDs, and stores CRS in metadata.
        Pipeline preserves an initial context dict and raises on empty pipeline.
        """
        features = [
            _make_geojson_feature(1, 2, 200.0, 1.5),
            _make_geojson_feature(2, 3, 300.0, 0.8),
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                "properties": {},
            },
        ]
        path = _write_temp_geojson(features)
        context = Pipeline().add(GeoJSONLoader(path)).run()
        os.remove(path)

        self.assertEqual(context["source_type"], "geojson")
        self.assertGreaterEqual(context["graph"].number_of_edges(), 3)
        self.assertEqual(context["graph"].nodes[2]["demand_kw"], 200.0)
        self.assertAlmostEqual(context["graph"].edges[1, 2]["length_km"], 1.5)
        self.assertIn("crs", context["metadata"])

        initial = {"project": "micro_grid"}
        context_with_initial = Pipeline().add(IEEELoader("ieee13")).run(context=initial)
        self.assertEqual(context_with_initial["project"], "micro_grid")
        self.assertIn("graph", context_with_initial)

        with self.assertRaises(Exception):
            Pipeline().run()


if __name__ == "__main__":
    unittest.main(verbosity=2)