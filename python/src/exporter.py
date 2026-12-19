"""
exporter.py

Responsible for assembling all enriched graph data into the two CSV files
expected by the Julia optimizer: nodes.csv and edges.csv.

CSVExporter : pipeline block
    Reads  context["graph"] — fully enriched graph (all features, no stochastic)
    Writes nodes.csv and edges.csv to the specified output directory

    nodes.csv columns (deterministic physical data only):
        node_id          : int   — contiguous 1 to N (guaranteed by IndexMapper)
        demand_kW        : float — electrical load in kW
        cost_Wi          : float — criticality weight 0.0 → 1.0
        is_bat_candidate : int   — battery installation eligibility (0 or 1)
        is_gen_candidate : int   — generator installation eligibility (0 or 1)
        is_pv_candidate  : int   — solar PV installation eligibility (0 or 1)
        max_pv_kW        : float — maximum installable solar capacity in kW
        is_root          : int   — substation flag (0 or 1)

    edges.csv columns (deterministic physical data only):
        edge_id              : int   — unique edge identifier
        source               : int   — source node ID (1 to N)
        target               : int   — target node ID (1 to N)
        length_km            : float — cable length in km
        capacity             : float — thermal capacity in kA (max_i_ka)
        is_switch_candidate  : int   — switch installation placeholder (0 or 1)

NOTE: prob_failure is NOT in these files per the CRN architecture.
All stochastic data lives in scenarios.json produced by JSONScenariosExporter.

Physical correctness validations:
    - All node_id values are in {1, ..., N} with no gaps
    - All source/target reference existing node_id values
    - All binary columns contain only 0 or 1
    - No NaN or null values in any column

Context keys read  : graph
Context keys written: nodes_df, edges_df, output_paths
"""

from __future__ import annotations

import os
import pandas as pd
import networkx as nx

from base_handler import Handler


class CSVExporter(Handler):
    """
    Args:
        output_dir : directory where the two CSV files will be written
    """

    def __init__(self, output_dir: str = "data/output/"):
        super().__init__()
        self.output_dir = output_dir

    def handle(self, context: dict) -> dict:
        graph = context["graph"]

        nodes_dataframe = self._build_nodes_dataframe(graph)
        edges_dataframe = self._build_edges_dataframe(graph)

        self._validate(nodes_dataframe, edges_dataframe)

        os.makedirs(self.output_dir, exist_ok=True)
        nodes_path = os.path.join(self.output_dir, "nodes.csv")
        edges_path = os.path.join(self.output_dir, "edges.csv")

        nodes_dataframe.to_csv(nodes_path, index=False)
        edges_dataframe.to_csv(edges_path, index=False)

        context["nodes_df"] = nodes_dataframe
        context["edges_df"] = edges_dataframe
        context["output_paths"] = {
            "nodes": nodes_path,
            "edges": edges_path,
        }

        return self.pass_to_next(context)

    def _build_nodes_dataframe(self, graph: nx.Graph) -> pd.DataFrame:
        rows = []
        for node, attributes in sorted(graph.nodes(data=True)):
            rows.append({
                "node_id":          int(node),
                "demand_kW":        float(attributes.get("demand_kw", 0.0)),
                "cost_Wi":          float(attributes.get("cost_Wi", 0.0)),
                "is_bat_candidate": int(attributes.get("is_bat_candidate", 0)),
                "is_gen_candidate": int(attributes.get("is_gen_candidate", 0)),
                "is_pv_candidate":  int(attributes.get("is_pv_candidate", 0)),
                "max_pv_kW":        float(attributes.get("max_pv_kW", 0.0)),
                "is_root":          int(1 if attributes.get("is_root", False) else 0),
            })
        return pd.DataFrame(rows)

    def _build_edges_dataframe(self, graph: nx.Graph) -> pd.DataFrame:
        rows = []
        for edge_index, (source, target, attributes) in enumerate(
            graph.edges(data=True)
        ):
            rows.append({
                "edge_id":             int(edge_index + 1),
                "source":              int(source),
                "target":              int(target),
                "length_km":           float(attributes.get("length_km", 0.0)),
                "capacity":            float(attributes.get("max_i_ka", 1.0)),
                "is_switch_candidate": int(attributes.get("is_switch_candidate", 1)),
            })
        return pd.DataFrame(rows)

    def _validate(
        self,
        nodes_dataframe: pd.DataFrame,
        edges_dataframe: pd.DataFrame,
    ) -> None:
        node_ids = set(nodes_dataframe["node_id"].tolist())
        n_nodes = len(node_ids)
        expected_ids = set(range(1, n_nodes + 1))

        if node_ids != expected_ids:
            raise ValueError(
                f"node_id values are not contiguous from 1 to {n_nodes}. "
                f"Missing: {expected_ids - node_ids}. "
                f"Run IndexMapper before CSVExporter."
            )

        edge_sources = set(edges_dataframe["source"].tolist())
        edge_targets = set(edges_dataframe["target"].tolist())
        unknown_nodes = (edge_sources | edge_targets) - node_ids
        if unknown_nodes:
            raise ValueError(
                f"Edges reference node IDs not in nodes.csv: {unknown_nodes}"
            )

        for binary_column in ["is_bat_candidate", "is_gen_candidate",
                               "is_pv_candidate", "is_root"]:
            invalid = nodes_dataframe[
                ~nodes_dataframe[binary_column].isin([0, 1])
            ]
            if not invalid.empty:
                raise ValueError(
                    f"Column '{binary_column}' contains non-binary values."
                )

        if edges_dataframe[~edges_dataframe["is_switch_candidate"].isin([0, 1])].shape[0] > 0:
            raise ValueError("Column 'is_switch_candidate' contains non-binary values.")

        if nodes_dataframe.isnull().any().any():
            raise ValueError("nodes.csv contains NaN values.")

        if edges_dataframe.isnull().any().any():
            raise ValueError("edges.csv contains NaN values.")