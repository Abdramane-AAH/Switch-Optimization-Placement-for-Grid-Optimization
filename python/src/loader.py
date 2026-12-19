"""
loader.py

Responsible for loading electrical network data from multiple sources
and converting them into a unified NetworkX graph G(N, E).
"""

from __future__ import annotations

import pandas as pd
import networkx as nx
import pandapower as pp
import geopandas as gpd
import opendssdirect as dss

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
            max_i_ka=float(line.get("max_i_ka", 1.0)),
        )

    return graph


def build_graph_from_opendss(master_dss_path: str) -> tuple[nx.Graph, dict]:
    dss.run_command(f"Compile '{master_dss_path}'")
    
    graph = nx.Graph()
    
    dss.Vsources.First()
    root_bus = dss.CktElement.BusNames()[0].split(".")[0].lower()
    
    node_demands = {}
    flag = dss.Loads.First()
    while flag > 0:
        bus = dss.CktElement.BusNames()[0].split(".")[0].lower()
        kw = dss.Loads.kW()
        node_demands[bus] = node_demands.get(bus, 0.0) + kw
        flag = dss.Loads.Next()
        
    for bus in dss.Circuit.AllBusNames():
        bus_clean = bus.lower()
        graph.add_node(
            bus_clean,
            name=bus_clean,
            demand_kw=node_demands.get(bus_clean, 0.0),
            is_root=(bus_clean == root_bus)
        )
        
    flag = dss.Lines.First()
    line_index = 1
    while flag > 0:
        bus1 = dss.Lines.Bus1().split(".")[0].lower()
        bus2 = dss.Lines.Bus2().split(".")[0].lower()
        
        if graph.has_node(bus1) and graph.has_node(bus2):
            graph.add_edge(
                bus1,
                bus2,
                line_id=line_index,
                name=dss.Lines.Name(),
                length_km=float(dss.Lines.Length()),
                max_i_ka=float(dss.Lines.NormAmps() / 1000.0)
            )
            line_index += 1
        flag = dss.Lines.Next()
        
    flag = dss.Transformers.First()
    while flag > 0:
        buses = dss.CktElement.BusNames()
        if len(buses) >= 2:
            bus1 = buses[0].split(".")[0].lower()
            bus2 = buses[1].split(".")[0].lower()
            if graph.has_node(bus1) and graph.has_node(bus2):
                kva = dss.Transformers.kVA()
                graph.add_edge(
                    bus1,
                    bus2,
                    line_id=line_index,
                    name=dss.Transformers.Name(),
                    length_km=0.0,
                    max_i_ka=float(kva / 1000.0)
                )
                line_index += 1
        flag = dss.Transformers.Next()
        
    metadata = {
        "n_buses": graph.number_of_nodes(),
        "n_lines": graph.number_of_edges()
    }
    
    return graph, metadata


class IEEELoader(Handler):
    _DSS_PATHS = {
        "ieee34":   "../data/raw/ieee34/ieee34.dss",
        "ieee123":  "../data/raw/ieee123/IEEE123Master.dss",
        "ieee8500": "../data/raw/ieee8500/master.dss",
    }

    def __init__(self, network_name: str):
        super().__init__()
        self.network_name = network_name.strip().lower()

    def handle(self, context: dict) -> dict:
        if self.network_name == "ieee13":
            net = self._build_ieee13()
            net = self._strip_resources(net)
            graph = build_graph_from_pandapower(net)
            metadata = {
                "network_name": self.network_name,
                "n_buses": len(net.bus),
                "n_lines": len(net.line),
            }
            context["net"] = net
        else:
            path = self._DSS_PATHS[self.network_name]
            graph, metadata = build_graph_from_opendss(path)
            metadata["network_name"] = self.network_name
            context["net"] = None

        context["source_type"] = self.network_name
        context["graph"] = graph
        context["metadata"] = metadata

        return self.pass_to_next(context)

    def _build_ieee13(self) -> pp.pandapowerNet:
        net = pp.create_empty_network()
        bus_names = ["650", "rg60", "632", "633", "634", "645", "646", "671", "692", "675", "680", "684", "611", "652"]
        bus_ids = {name: pp.create_bus(net, vn_kv=4.16, name=f"Bus_{name}") for name in bus_names}
        pp.create_ext_grid(net, bus=bus_ids["650"], vm_pu=1.0, name="Substation")
        lines = [("650", "rg60"), ("rg60", "632"), ("632", "633"), ("633", "634"), ("632", "645"), ("645", "646"), ("632", "671"), ("671", "684"), ("671", "692"), ("692", "675"), ("671", "680"), ("684", "611"), ("684", "652")]
        for s, t in lines:
            pp.create_line_from_parameters(net, from_bus=bus_ids[s], to_bus=bus_ids[t], length_km=0.3, r_ohm_per_km=0.3, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0, name=f"Line_{s}_{t}")
        loads = {"634": 160.0, "645": 170.0, "646": 230.0, "652": 128.0, "671": 385.0, "675": 485.0, "692": 170.0, "611": 170.0}
        for b, p in loads.items():
            pp.create_load(net, bus=bus_ids[b], p_mw=p/1000.0, q_mvar=0.0, name=f"Load_{b}")
        return net

    def _strip_resources(self, net: pp.pandapowerNet) -> pp.pandapowerNet:
        for table in ["storage", "sgen", "switch"]:
            df = getattr(net, table)
            df.drop(df.index, inplace=True)
        return net


class OpenDSSLoader(Handler):
    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        graph, metadata = build_graph_from_opendss(self.file_path)
        context["net"] = None
        context["source_type"] = "opendss"
        context["source_path"] = self.file_path
        context["graph"] = graph
        context["metadata"] = metadata
        return self.pass_to_next(context)


class CSVLoader(Handler):
    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        df = pd.read_csv(self.file_path)
        graph = self._build_graph(df)
        if not nx.is_connected(graph):
            raise ValueError("The graph built from the CSV contains disconnected islands.")
        context["source_type"] = "csv"
        context["source_path"] = self.file_path
        context["graph"] = graph
        context["metadata"] = {"n_buses": graph.number_of_nodes(), "n_lines": graph.number_of_edges()}
        return self.pass_to_next(context)

    def _build_graph(self, df: pd.DataFrame) -> nx.Graph:
        graph = nx.Graph()
        node_demands: dict[int, float] = {}
        for _, row in df.iterrows():
            s, t = int(row["source"]), int(row["target"])
            if s not in node_demands: node_demands[s] = 0.0
            node_demands[t] = node_demands.get(t, 0.0) + float(row["demand_kw"])
        for node_id, demand in node_demands.items():
            graph.add_node(node_id, name=str(node_id), demand_kw=demand)
        for i, row in df.iterrows():
            graph.add_edge(int(row["source"]), int(row["target"]), line_id=i, name=row.get("line_name", f"Line_{i}"), length_km=float(row["length_km"]), max_i_ka=float(row.get("capacity", 1.0)))
        return graph


class GeoJSONLoader(Handler):
    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def handle(self, context: dict) -> dict:
        gdf = gpd.read_file(self.file_path)
        graph = self._build_graph(gdf)
        context["source_type"] = "geojson"
        context["source_path"] = self.file_path
        context["graph"] = graph
        context["metadata"] = {"n_buses": graph.number_of_nodes(), "n_lines": graph.number_of_edges(), "crs": str(gdf.crs)}
        return self.pass_to_next(context)

    def _build_graph(self, gdf) -> nx.Graph:
        graph = nx.Graph()
        for i, row in gdf.iterrows():
            s, t = int(row.get("source_id", i * 2)), int(row.get("target_id", i * 2 + 1))
            d, l = float(row.get("demand_kw", 0.0)), float(row.get("length_km", 0.0))
            if not graph.has_node(s): graph.add_node(s, name=str(s), demand_kw=0.0)
            if not graph.has_node(t): graph.add_node(t, name=str(t), demand_kw=d)
            graph.add_edge(s, t, line_id=i, length_km=l, max_i_ka=float(row.get("capacity", 1.0)))
        return graph