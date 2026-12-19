"""
json_exporter.py

Responsible for translating the raw Python scenario dicts into the
scenarios.json format expected by the Julia CRN optimizer.

JSONScenariosExporter : pipeline block
    Must run AFTER CSVExporter to guarantee absolute indexing consistency.
    Reads nodes.csv and edges.csv from disk to lock the canonical order.

    Reads  context["scenarios"]   — raw scenario list from any simulator
    Reads  nodes.csv, edges.csv   — from disk (written by CSVExporter)
    Writes scenarios.json         — K scenario objects for Julia

Output format (per Julia interface contract):
    [
      {
        "node_failures":   [1.0, 1.0, 0.0, ...],  — 1.0=alive, 0.0=failed
        "edge_failures":   [1.0, 0.0, 1.0, ...],  — same convention
        "node_demands_kW": [5.0, 12.5, 2.1, ...]  — integrated energy kWh
      },
      ...
    ]

Absolute indexing rule (critical for Julia matrix projection):
    index 0 of node_failures → line 1 of nodes.csv (node_id=1)
    index 4 of edge_failures → line 5 of edges.csv (edge_id=5)
    Any ordering mismatch produces physically wrong investment decisions.

Edge bidirectionality:
    NetworkX undirected graphs store edges as (u,v) or (v,u) arbitrarily.
    Both orientations are checked when translating line_outages.

Context keys read  : scenarios
Context keys written: json_output_path
"""

from __future__ import annotations

import json
import os
import pandas as pd

from base_handler import Handler


class JSONScenariosExporter(Handler):
    """
    Args:
        output_path : path to the output scenarios.json file
        csv_dir     : directory containing nodes.csv and edges.csv
    """

    def __init__(
        self,
        output_path: str = "data/output/scenarios.json",
        csv_dir: str = "data/output/",
    ):
        super().__init__()
        self.output_path = output_path
        self.csv_dir = csv_dir

    def handle(self, context: dict) -> dict:
        nodes_dataframe = pd.read_csv(os.path.join(self.csv_dir, "nodes.csv"))
        edges_dataframe = pd.read_csv(os.path.join(self.csv_dir, "edges.csv"))

        node_order = nodes_dataframe["node_id"].tolist()
        base_demands = dict(
            zip(nodes_dataframe["node_id"], nodes_dataframe["demand_kW"])
        )
        edge_order = list(
            zip(edges_dataframe["source"], edges_dataframe["target"])
        )

        formatted_scenarios = [
            self._format_scenario(scenario, node_order, edge_order, base_demands)
            for scenario in context["scenarios"]
        ]

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, "w") as output_file:
            json.dump(formatted_scenarios, output_file, indent=2)

        context["json_output_path"] = self.output_path

        return self.pass_to_next(context)

    def _format_scenario(
        self,
        scenario: dict,
        node_order: list,
        edge_order: list,
        base_demands: dict,
    ) -> dict:
        node_failures = [
            0.0 if scenario["node_outages"].get(node, False) else 1.0
            for node in node_order
        ]

        edge_failures = []
        for source, target in edge_order:
            is_failed = scenario["line_outages"].get(
                (source, target),
                scenario["line_outages"].get((target, source), False),
            )
            edge_failures.append(0.0 if is_failed else 1.0)

        node_demands_kwh = [
            float(scenario["node_energy_kWh"].get(node, base_demands.get(node, 0.0)))
            for node in node_order
        ]

        return {
            "node_failures":   node_failures,
            "edge_failures":   edge_failures,
            "node_demands_kW": node_demands_kwh,
        }