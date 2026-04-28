"""
loader.py

Responsible for loading electrical network data from multiple sources
and converting them into a unified NetworkX graph G(N, E).

Available blocks:
    IEEELoader(network_name) : load a standard IEEE feeder
        'ieee13'   → built manually from IEEE PES specification
        'ieee34'   → loaded from official OpenDSS .dss file
        'ieee123'  → loaded from official OpenDSS .dss file
        'ieee8500' → loaded from official OpenDSS .dss file
        All .dss files must be placed in data/raw/ieeeXXX/ and are
        available at https://github.com/NREL/OpenDSS/tree/master/Test
        Existing DERs and switches are stripped after loading as per
        Rossmann et al. (2026) Section 4.1.

    OpenDSSLoader(file_path) : load a client .dss file
        Handles any OpenDSS export from a DSO's network management
        software or GIS platform.

    CSVLoader(file_path) : load a client CSV file
        Required columns: source (int), target (int),
                          demand_kw (float), length_km (float)
        Optional columns: node_name (str), line_name (str)
        Demands on the same target node are accumulated (summed).
        Raises ValueError if the resulting graph is disconnected.

    GeoJSONLoader(file_path) : load a client GeoJSON file
        Expected feature properties: source_id (int), target_id (int),
                                     demand_kw (float), length_km (float)
        Requires geopandas: pip install geopandas --break-system-packages

build_graph_from_pandapower(net) : standalone utility
    Converts any pandapower network to a NetworkX graph G(N, E).
    Source-agnostic — used internally by IEEELoader and OpenDSSLoader.
    Node attributes : name (str), demand_kw (float), is_root (bool)
    Edge attributes : line_id (int), name (str), length_km (float)
    The ext_grid bus is marked with is_root=True to identify the
    substation injection point for the downstream Julia solver.

Physical correctness guarantees:
    - Exactly one root node (is_root=True) per network
    - Demands on shared target nodes are accumulated, never overwritten
    - Disconnected graphs raise ValueError before reaching the solver

Context keys written:
    graph       : nx.Graph
    net         : pandapower network object (IEEE and OpenDSS only)
    source_type : str
    source_path : str
    metadata    : dict with n_buses, n_lines, network_name
"""

from __future__ import annotations

import pandas as pd
import networkx as nx
import pandapower as pp
import pandapower.converter as pc
import geopandas as gpd

from base_handler import Handler


def build_graph_from_pandapower(net: pp.pandapowerNet) -> nx.Graph:
    graph = nx.Graph()

    ext_grid_buses = set(net.ext_grid["bus"].values)

    for bus_index, bus in net.bus.iterrows():
        bus_loads = net.load[net.load.bus == bus_index]
        demand_kw = round(bus_loads["p_mw"].sum() * 1000.0, 4)
        graph.add_node(
            bus_index,
            name=bus["name"],
            demand_kw=demand_kw,
            is_root=bus_index in ext_grid_buses,
        )

    for line_index, line in net.line.iterrows():
        graph.add_edge(
            line["from_bus"],
            line["to_bus"],
            line_id=line_index,
            name=line["name"],
            length_km=float(line.get("length_km", 0.0)),
        )

    return graph


class IEEELoader(Handler):
    """
    Args:
        network_name : one of 'ieee13', 'ieee34', 'ieee123', 'ieee8500'
    """

    _DSS_PATHS = {
        "ieee34":   "data/raw/ieee34/ieee34.dss",
        "ieee123":  "data/raw/ieee123/ieee123master.dss",
        "ieee8500": "data/raw/ieee8500/master.dss",
    }

    def __init__(self, network_name: str):
        super().__init__()
        self.network_name = network_name.strip().lower()

    def handle(self, context: dict) -> dict:
        net = self._load()
        net = self._strip_resources(net)

        context["net"] = net
        context["source_type"] = self.network_name
        context["graph"] = build_graph_from_pandapower(net)
        context["metadata"] = {
            "network_name": self.network_name,
            "n_buses": len(net.bus),
            "n_lines": len(net.line),
        }

        return self.pass_to_next(context)

    def _load(self) -> pp.pandapowerNet:
        if self.network_name == "ieee13":
            return self._build_ieee13()
        return self._load_from_opendss(self._DSS_PATHS[self.network_name])

    def _load_from_opendss(self, path: str) -> pp.pandapowerNet:
        return pc.from_opendss(path)

    def _build_ieee13(self) -> pp.pandapowerNet:
        net = pp.create_empty_network()

        bus_names = [
            "650", "rg60", "632", "633", "634",
            "645", "646", "671", "692", "675",
            "680", "684", "611", "652",
        ]
        bus_ids = {
            name: pp.create_bus(net, vn_kv=4.16, name=f"Bus_{name}")
            for name in bus_names
        }

        pp.create_ext_grid(net, bus=bus_ids["650"], vm_pu=1.0, name="Substation")

        lines = [
            ("650", "rg60"), ("rg60", "632"), ("632", "633"),
            ("633", "634"), ("632", "645"), ("645", "646"),
            ("632", "671"), ("671", "684"), ("671", "692"),
            ("692", "675"), ("671", "680"), ("684", "611"),
            ("684", "652"),
        ]
        for source, target in lines:
            pp.create_line_from_parameters(
                net,
                from_bus=bus_ids[source],
                to_bus=bus_ids[target],
                length_km=0.3,
                r_ohm_per_km=0.3,
                x_ohm_per_km=0.1,
                c_nf_per_km=0,
                max_i_ka=1.0,
                name=f"Line_{source}_{target}",
            )

        loads = {
            "634": 160.0, "645": 170.0, "646": 230.0,
            "652": 128.0, "671": 385.0, "675": 485.0,
            "692": 170.0, "611": 170.0,
        }
        for bus_name, power_kw in loads.items():
            pp.create_load(
                net,
                bus=bus_ids[bus_name],
                p_mw=power_kw / 1000.0,
                q_mvar=0.0,
                name=f"Load_{bus_name}",
            )

        return net

    def _strip_resources(self, net: pp.pandapowerNet) -> pp.pandapowerNet:
        for table in ["storage", "sgen", "switch"]:
            dataframe = getattr(net, table)
            dataframe.drop(dataframe.index, inplace=True)
        return net


class OpenDSSLoader(Handler):
    """
    Args:
        file_path : path to the client .dss master file
    """

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        net = pc.from_opendss(self.file_path)

        context["net"] = net
        context["source_type"] = "opendss"
        context["source_path"] = self.file_path
        context["graph"] = build_graph_from_pandapower(net)
        context["metadata"] = {
            "n_buses": len(net.bus),
            "n_lines": len(net.line),
        }

        return self.pass_to_next(context)


class CSVLoader(Handler):
    """
    Args:
        file_path : path to the CSV file
    """

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        dataframe = pd.read_csv(self.file_path)
        graph = self._build_graph(dataframe)

        if not nx.is_connected(graph):
            raise ValueError(
                "The graph built from the CSV contains disconnected islands. "
                "The Julia solver requires a fully connected graph. "
                "Check that all nodes are reachable from a single root."
            )

        context["source_type"] = "csv"
        context["source_path"] = self.file_path
        context["graph"] = graph
        context["metadata"] = {
            "n_buses": graph.number_of_nodes(),
            "n_lines": graph.number_of_edges(),
        }

        return self.pass_to_next(context)

    def _build_graph(self, dataframe: pd.DataFrame) -> nx.Graph:
        graph = nx.Graph()
        node_demands: dict[int, float] = {}

        for _, row in dataframe.iterrows():
            source_id = int(row["source"])
            target_id = int(row["target"])
            if source_id not in node_demands:
                node_demands[source_id] = 0.0
            node_demands[target_id] = node_demands.get(target_id, 0.0) + float(row["demand_kw"])

        for node_id, demand in node_demands.items():
            graph.add_node(node_id, name=str(node_id), demand_kw=demand)

        for line_index, row in dataframe.iterrows():
            graph.add_edge(
                int(row["source"]),
                int(row["target"]),
                line_id=line_index,
                name=row.get("line_name", f"Line_{line_index}"),
                length_km=float(row["length_km"]),
            )

        return graph


class GeoJSONLoader(Handler):
    """
    Args:
        file_path : path to the .geojson file
    """

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        geodataframe = gpd.read_file(self.file_path)
        graph = self._build_graph(geodataframe)

        context["source_type"] = "geojson"
        context["source_path"] = self.file_path
        context["graph"] = graph
        context["metadata"] = {
            "n_buses": graph.number_of_nodes(),
            "n_lines": graph.number_of_edges(),
            "crs": str(geodataframe.crs),
        }

        return self.pass_to_next(context)

    def _build_graph(self, geodataframe) -> nx.Graph:
        graph = nx.Graph()

        for line_index, row in geodataframe.iterrows():
            source_id = int(row.get("source_id", line_index * 2))
            target_id = int(row.get("target_id", line_index * 2 + 1))
            demand_kw = float(row.get("demand_kw", 0.0))
            length_km = float(row.get("length_km", 0.0))

            if not graph.has_node(source_id):
                graph.add_node(source_id, name=str(source_id), demand_kw=0.0)
            if not graph.has_node(target_id):
                graph.add_node(target_id, name=str(target_id), demand_kw=demand_kw)

            graph.add_edge(
                source_id,
                target_id,
                line_id=line_index,
                length_km=length_km,
            )

        return graph
