"""In-memory and JSON-serializable NetworkX store for SciHeteroGraph."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import networkx as nx

from .schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta


class SciHeteroGraph:
    """Heterogeneous multigraph storing scientific papers, sections, text, tables, figures, equations, and benchmarks."""

    def __init__(self) -> None:
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._nodes: dict[str, GraphNode] = {}
        self._papers: dict[str, PaperMeta] = {}

    def add_paper_meta(self, meta: PaperMeta) -> None:
        """Register bibliographic metadata for a paper."""
        self._papers[meta.paper_id] = meta

    def get_paper_meta(self, paper_id: str) -> PaperMeta | None:
        """Return bibliographic metadata if registered."""
        return self._papers.get(paper_id)

    def list_papers(self) -> list[PaperMeta]:
        """Return all registered paper metadata records."""
        return list(self._papers.values())

    def add_node(self, node: GraphNode) -> None:
        """Insert or update a GraphNode in the heterogeneous graph."""
        self._nodes[node.node_id] = node
        self._graph.add_node(
            node.node_id,
            node_type=node.node_type.value,
            paper_id=node.paper_id,
        )

    def has_node(self, node_id: str) -> bool:
        """Return True if node_id exists."""
        return node_id in self._nodes

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return GraphNode by ID, or None if missing."""
        return self._nodes.get(node_id)

    def iter_nodes(self, node_types: Iterable[NodeType] | None = None, paper_id: str | None = None) -> list[GraphNode]:
        """Return nodes optionally filtered by NodeType and/or paper_id."""
        allowed = {nt for nt in node_types} if node_types is not None else None
        results: list[GraphNode] = []
        for node in self._nodes.values():
            if allowed is not None and node.node_type not in allowed:
                continue
            if paper_id is not None and node.paper_id != paper_id:
                continue
            results.append(node)
        return results

    def add_edge(self, edge: GraphEdge) -> None:
        """Insert a directed GraphEdge, deduplicating identical (src, dst, edge_type, metadata) keys."""
        if edge.src not in self._nodes or edge.dst not in self._nodes:
            raise KeyError(f"Both endpoints must exist before adding edge: {edge.src} -> {edge.dst}")
        key = edge.edge_type.value
        for existing_data in (self._graph.get_edge_data(edge.src, edge.dst) or {}).values():
            if existing_data.get("edge_type") == key and existing_data.get("metadata") == edge.metadata:
                return
        self._graph.add_edge(edge.src, edge.dst, edge_type=key, metadata=edge.metadata)

    def get_outgoing(
        self,
        node_id: str,
        edge_types: Iterable[EdgeType] | None = None,
    ) -> list[tuple[GraphEdge, GraphNode]]:
        """Return outgoing (edge, dst_node) pairs optionally filtered by EdgeType."""
        if node_id not in self._graph:
            return []
        allowed = {et.value for et in edge_types} if edge_types is not None else None
        results: list[tuple[GraphEdge, GraphNode]] = []
        for _, dst, data in self._graph.out_edges(node_id, data=True):
            etype_str = data.get("edge_type")
            if allowed is not None and etype_str not in allowed:
                continue
            dst_node = self._nodes.get(dst)
            if dst_node is None:
                continue
            results.append(
                (
                    GraphEdge(
                        src=node_id,
                        dst=dst,
                        edge_type=EdgeType(etype_str),
                        metadata=dict(data.get("metadata", {})),
                    ),
                    dst_node,
                )
            )
        return results

    def get_incoming(
        self,
        node_id: str,
        edge_types: Iterable[EdgeType] | None = None,
    ) -> list[tuple[GraphEdge, GraphNode]]:
        """Return incoming (edge, src_node) pairs optionally filtered by EdgeType."""
        if node_id not in self._graph:
            return []
        allowed = {et.value for et in edge_types} if edge_types is not None else None
        results: list[tuple[GraphEdge, GraphNode]] = []
        for src, _, data in self._graph.in_edges(node_id, data=True):
            etype_str = data.get("edge_type")
            if allowed is not None and etype_str not in allowed:
                continue
            src_node = self._nodes.get(src)
            if src_node is None:
                continue
            results.append(
                (
                    GraphEdge(
                        src=src,
                        dst=node_id,
                        edge_type=EdgeType(etype_str),
                        metadata=dict(data.get("metadata", {})),
                    ),
                    src_node,
                )
            )
        return results

    def get_refs(self, node_id: str, direction: str = "both") -> dict[str, list[tuple[GraphEdge, GraphNode]]]:
        """Follow REFERS_TO (outgoing) and REFERENCED_BY (incoming) edges."""
        out: dict[str, list[tuple[GraphEdge, GraphNode]]] = {
            "refers_to": [],
            "referenced_by": [],
        }
        if direction in ("out", "outgoing", "both"):
            out["refers_to"] = self.get_outgoing(node_id, [EdgeType.REFERS_TO])
        if direction in ("in", "incoming", "both"):
            out["referenced_by"] = self.get_incoming(node_id, [EdgeType.REFERS_TO])
        return out

    def get_neighbors_seq(self, node_id: str) -> dict[str, list[GraphNode]]:
        """Follow NEXT edges forward and backward to expand surrounding paragraph context."""
        next_nodes = [dst_node for _, dst_node in self.get_outgoing(node_id, [EdgeType.NEXT])]
        prev_nodes = [src_node for _, src_node in self.get_incoming(node_id, [EdgeType.NEXT])]
        return {"prev": prev_nodes, "next": next_nodes}

    def expand_citations(self, node_id: str) -> dict[str, list[tuple[GraphEdge, GraphNode]]]:
        """Follow CITES outgoing and incoming edges across papers/paragraphs."""
        cites = self.get_outgoing(node_id, [EdgeType.CITES])
        cited_by = self.get_incoming(node_id, [EdgeType.CITES])
        # If querying a PAPER node, also expose outgoing CITES from its paragraphs.
        node = self.get_node(node_id)
        if node is not None and node.node_type == NodeType.PAPER:
            seen = {(e.src, e.dst) for e, _ in cites}
            for para in self.iter_nodes([NodeType.PARAGRAPH], paper_id=node.paper_id):
                for edge, dst_node in self.get_outgoing(para.node_id, [EdgeType.CITES]):
                    if (edge.src, edge.dst) not in seen:
                        cites.append((edge, dst_node))
                        seen.add((edge.src, edge.dst))
        return {"cites": cites, "cited_by": cited_by}

    def expand_benchmark_hub(self, node_id: str) -> dict[str, list[GraphNode]]:
        """Execute 2-hop jump via BENCHMARK hub nodes (e.g., Paper A Table -> Benchmark -> Paper B Fig/Table)."""
        node = self.get_node(node_id)
        if node is None:
            return {"hubs": [], "peer_nodes": []}
        hubs: list[GraphNode] = []
        if node.node_type == NodeType.BENCHMARK:
            hubs = [node]
        else:
            hubs = [dst for _, dst in self.get_outgoing(node_id, [EdgeType.EVALUATES_ON])]
            if node.node_type == NodeType.PAPER:
                seen_hub_ids = {h.node_id for h in hubs}
                for child in self.iter_nodes([NodeType.TABLE, NodeType.FIGURE], paper_id=node.paper_id):
                    for _, h in self.get_outgoing(child.node_id, [EdgeType.EVALUATES_ON]):
                        if h.node_id not in seen_hub_ids:
                            hubs.append(h)
                            seen_hub_ids.add(h.node_id)

        peer_nodes: list[GraphNode] = []
        seen_peers = {node_id}
        for hub in hubs:
            for _, src_node in self.get_incoming(hub.node_id, [EdgeType.EVALUATES_ON]):
                if src_node.node_id not in seen_peers:
                    peer_nodes.append(src_node)
                    seen_peers.add(src_node.node_id)
        return {"hubs": hubs, "peer_nodes": peer_nodes}

    def stats(self) -> dict[str, dict[str, int] | int]:
        """Return counts by NodeType and EdgeType."""
        node_counts = Counter(node.node_type.value for node in self._nodes.values())
        edge_counts = Counter(data.get("edge_type", "UNKNOWN") for _, _, data in self._graph.edges(data=True))
        return {
            "num_papers": len(self._papers),
            "num_nodes": len(self._nodes),
            "num_edges": self._graph.number_of_edges(),
            "node_types": dict(sorted(node_counts.items())),
            "edge_types": dict(sorted(edge_counts.items())),
        }

    def to_dict(self) -> dict:
        """Serialize the full graph into JSON-compatible dictionaries."""
        edges: list[dict] = []
        for src, dst, data in self._graph.edges(data=True):
            edges.append(
                {
                    "src": src,
                    "dst": dst,
                    "edge_type": data.get("edge_type"),
                    "metadata": data.get("metadata", {}),
                }
            )
        return {
            "papers": [meta.to_dict() for meta in self._papers.values()],
            "nodes": [node.to_dict() for node in self._nodes.values()],
            "edges": edges,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> SciHeteroGraph:
        """Reconstruct a SciHeteroGraph from serialized dictionary data."""
        store = cls()
        for p in payload.get("papers", []):
            store.add_paper_meta(PaperMeta.from_dict(p))
        for n in payload.get("nodes", []):
            store.add_node(GraphNode.from_dict(n))
        for e in payload.get("edges", []):
            store.add_edge(GraphEdge.from_dict(e))
        return store

    def save_json(self, path: str | Path) -> Path:
        """Persist the graph as a UTF-8 JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> SciHeteroGraph:
        """Load a SciHeteroGraph from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
