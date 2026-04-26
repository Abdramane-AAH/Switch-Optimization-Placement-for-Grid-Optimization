"""
mapper.py

Responsible for remapping raw node identifiers to a strict contiguous
integer index ranging from 1 to N.

IndexMapper : single pipeline block
    Reads  context["graph"] — raw graph from any loader
    Writes context["graph"] — remapped graph (node IDs 1 → N)
           context["index_mapping"] — { original_id → new_id }
           context["reverse_mapping"] — { new_id → original_id }

Physical correctness guarantees:
    - Node IDs are strictly contiguous integers from 1 to N
    - All node attributes (demand_kw, name, is_root, original_id) are preserved
    - All edge attributes (line_id, name, length_km) are preserved
    - Exactly one root node survives remapping with is_root=True
    - Mapping is deterministic: sorted original IDs always produce same result
"""

from __future__ import annotations
import networkx as nx
from base_handler import Handler

class IndexMapper(Handler):
    """
    Remap all node identifiers to contiguous integers from 1 to N.
    Nodes are sorted before mapping to guarantee deterministic output.
    The original identifier is preserved as node attribute original_id.
    """

    def handle(self, context: dict) -> dict:
        original_graph = context["graph"]
        index_mapping = self._build_mapping(original_graph)
        remapped_graph = self._apply_mapping(original_graph, index_mapping)
        reverse_mapping = {new: original for original, new in index_mapping.items()}

        context["graph"] = remapped_graph
        context["index_mapping"] = index_mapping
        context["reverse_mapping"] = reverse_mapping

        return self.pass_to_next(context)

    def _build_mapping(self, graph: nx.Graph) -> dict:
        return {
            original_id: new_id
            for new_id, original_id in enumerate(sorted(graph.nodes()), start=1)
        }

    def _apply_mapping(self, graph: nx.Graph, index_mapping: dict) -> nx.Graph:
        remapped_graph = nx.Graph()

        for original_id, attributes in graph.nodes(data=True):
            new_id = index_mapping[original_id]
            remapped_graph.add_node(
                new_id,
                **attributes,
                original_id=original_id,
            )

        for source, target, attributes in graph.edges(data=True):
            remapped_graph.add_edge(
                index_mapping[source],
                index_mapping[target],
                **attributes,
            )

        return remapped_graph