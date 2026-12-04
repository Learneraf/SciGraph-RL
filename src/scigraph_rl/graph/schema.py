"""Schema definitions for the native scientific multimodal heterogeneous graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class NodeType(str, Enum):
    """Node types in the scientific heterogeneous graph."""

    PAPER = "PAPER"
    SECTION = "SECTION"
    PARAGRAPH = "PARAGRAPH"
    TABLE = "TABLE"
    FIGURE = "FIGURE"
    EQUATION = "EQUATION"
    BENCHMARK = "BENCHMARK"


class EdgeType(str, Enum):
    """Directed structural and semantic edge types."""

    CONTAINS = "CONTAINS"
    NEXT = "NEXT"
    REFERS_TO = "REFERS_TO"
    CITES = "CITES"
    EVALUATES_ON = "EVALUATES_ON"


@dataclass
class PaperMeta:
    """Bibliographic metadata for an indexed scientific paper."""

    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    bibtex: str = ""
    arxiv_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperMeta:
        return cls(
            paper_id=data["paper_id"],
            title=data.get("title", ""),
            authors=list(data.get("authors", [])),
            year=data.get("year"),
            abstract=data.get("abstract", ""),
            bibtex=data.get("bibtex", ""),
            arxiv_id=data.get("arxiv_id"),
        )


@dataclass
class GraphNode:
    """Unified node representation across all scientific modalities."""

    node_id: str
    node_type: NodeType
    paper_id: str
    title: str = ""
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "paper_id": self.paper_id,
            "title": self.title,
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphNode:
        return cls(
            node_id=data["node_id"],
            node_type=NodeType(data["node_type"]),
            paper_id=data["paper_id"],
            title=data.get("title", ""),
            text=data.get("text", ""),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class GraphEdge:
    """Directed heterogeneous edge connecting two GraphNode IDs."""

    src: str
    dst: str
    edge_type: EdgeType
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "edge_type": self.edge_type.value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphEdge:
        return cls(
            src=data["src"],
            dst=data["dst"],
            edge_type=EdgeType(data["edge_type"]),
            metadata=dict(data.get("metadata", {})),
        )
