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

class TestLoader(unittest.TestCase):

    def test_build_graph_structure_and_attributes(self):
        """
        build_graph_from_pandapower produces a graph whose node and edge
        counts match the pandapower network, demand_kw is correctly computed
        from MW to kW, and nodes with no load default to 0.0.
        """
        net = _minimal_pandapower_net()
        graph = build_graph_from_pandapower(net)

        self.assertEqual(graph.number_of_nodes(), len(net.bus))
        self.assertEqual(graph.number_of_edges(), len(net.line))

        for node, attributes in graph.nodes(data=True):
            self.assertIn("demand_kw", attributes)
            self.assertIn("length_km" if False else "name", attributes)
            bus_loads = net.load[net.load.bus == node]
            expected_demand = round(bus_loads["p_mw"].sum() * 1000.0, 4)
            self.assertAlmostEqual(attributes["demand_kw"], expected_demand, places=4)

        for _, _, attributes in graph.edges(data=True):
            self.assertIn("length_km", attributes)
            self.assertIn("line_id", attributes)

    def test_build_graph_empty_network(self):
        """
        build_graph_from_pandapower on an empty pandapower network
        produces an empty graph with zero nodes and zero edges.
        """
        graph = build_graph_from_pandapower(pp.create_empty_network())
        self.assertEqual(graph.number_of_nodes(), 0)
        self.assertEqual(graph.number_of_edges(), 0)

    def test_ieee13_topology_and_strip(self):
        """
        IEEELoader('ieee13') produces exactly 14 nodes and 13 edges,
        the graph is connected, all DERs are stripped, and known load
        nodes carry non-zero demand while junction nodes carry zero demand.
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

        loaded_buses = {"Bus_634", "Bus_645", "Bus_646", "Bus_652",
                        "Bus_671", "Bus_675", "Bus_692", "Bus_611"}
        junction_buses = {"Bus_650", "Bus_rg60", "Bus_632", "Bus_680"}

        for node, attributes in graph.nodes(data=True):
            if attributes["name"] in loaded_buses:
                self.assertGreater(attributes["demand_kw"], 0.0)
            if attributes["name"] in junction_buses:
                self.assertEqual(attributes["demand_kw"], 0.0)

    def test_ieee13_source_type_and_metadata_consistency(self):
        """
        IEEELoader sets source_type to 'ieee13', and metadata n_buses
        and n_lines match the actual graph node and edge counts.
        Case and whitespace in network_name are handled transparently.
        """
        context_clean = Pipeline().add(IEEELoader("ieee13")).run()
        context_messy = Pipeline().add(IEEELoader("  IEEE13  ")).run()

        self.assertEqual(context_clean["source_type"], "ieee13")
        self.assertEqual(
            context_clean["metadata"]["n_buses"],
            context_clean["graph"].number_of_nodes(),
        )
        self.assertEqual(
            context_clean["metadata"]["n_lines"],
            context_clean["graph"].number_of_edges(),
        )
        self.assertEqual(
            context_clean["graph"].number_of_nodes(),
            context_messy["graph"].number_of_nodes(),
        )

    def test_ieee_dss_paths_coverage(self):
        """
        IEEE 34, 123 and 8500 are registered in _DSS_PATHS and
        ieee13 is absent since it is built manually.
        An unknown network name raises an exception.
        """
        self.assertIn("ieee34", IEEELoader._DSS_PATHS)
        self.assertIn("ieee123", IEEELoader._DSS_PATHS)
        self.assertIn("ieee8500", IEEELoader._DSS_PATHS)
        self.assertNotIn("ieee13", IEEELoader._DSS_PATHS)

        with self.assertRaises(Exception):
            Pipeline().add(IEEELoader("ieee999")).run()

    def test_csv_loader_node_edge_structure_and_demands(self):
        """
        CSVLoader correctly builds a graph from a CSV file: node and edge
        counts are right, demand_kw is assigned to target nodes, source
        nodes default to 0.0, and length_km is stored on edges.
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
        self.assertEqual(graph.nodes[3]["demand_kw"], 250.0)
        self.assertAlmostEqual(graph.edges[1, 2]["length_km"], 0.5)
        self.assertEqual(
            context["metadata"]["n_buses"],
            graph.number_of_nodes(),
        )

    def test_csv_loader_scales_to_large_network(self):
        """
        CSVLoader handles a chain of 200 edges (201 nodes) without errors,
        producing a connected graph with correct counts.
        """
        rows = [
            {"source": i, "target": i + 1, "demand_kw": float(i * 10), "length_km": 0.1}
            for i in range(1, 201)
        ]
        path = _write_temp_csv(rows)
        context = Pipeline().add(CSVLoader(path)).run()
        os.remove(path)

        graph = context["graph"]
        self.assertEqual(graph.number_of_nodes(), 201)
        self.assertEqual(graph.number_of_edges(), 200)
        self.assertTrue(nx.is_connected(graph))

    def test_pipeline_preserves_initial_context_and_raises_on_empty(self):
        """
        Pipeline.run() with a pre-existing context dict preserves all
        existing keys while adding new ones. An empty pipeline raises
        an exception immediately.
        """
        initial = {"project": "micro_grid", "version": 1}
        context = Pipeline().add(IEEELoader("ieee13")).run(context=initial)

        self.assertEqual(context["project"], "micro_grid")
        self.assertEqual(context["version"], 1)
        self.assertIn("graph", context)

        with self.assertRaises(Exception):
            Pipeline().run()

    def test_pipeline_reset_and_reuse(self):
        """
        Pipeline.reset() clears all handlers so the pipeline can be
        reused with a different block sequence without side effects.
        """
        pipeline = Pipeline().add(IEEELoader("ieee13"))
        context_first = pipeline.run()

        pipeline.reset()
        with self.assertRaises(Exception):
            pipeline.run()

        rows = [{"source": 1, "target": 2, "demand_kw": 100.0, "length_km": 0.5}]
        path = _write_temp_csv(rows)
        pipeline.add(CSVLoader(path))
        context_second = pipeline.run()
        os.remove(path)

        self.assertEqual(context_first["source_type"], "ieee13")
        self.assertEqual(context_second["source_type"], "csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)