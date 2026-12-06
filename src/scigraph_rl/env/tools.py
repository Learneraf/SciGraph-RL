"""Five asymmetric-cost tools over SciHeteroGraph with OpenAI tool schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import requests

from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import GraphNode, NodeType
from scigraph_rl.graph.store import SciHeteroGraph

from .table_sandbox import grid_to_dataframe, run_table_python
from .vlm_client import BaseVLMClient, MockVLMClient


DEFAULT_TOOL_COSTS: dict[str, float] = {
    "search_nodes": 0.05,
    "jump_ref": 0.05,
    "expand_graph": 0.05,
    "query_table_python": 0.10,
    "inspect_figure_vlm": 1.00,
}


@dataclass
class ToolResult:
    """Structured result produced by every tool invocation."""

    ok: bool
    tool_name: str
    observation: str
    accessed_nodes: list[str] = field(default_factory=list)
    cost: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


def _format_node_brief(node: GraphNode) -> str:
    """Format a node concisely for multi-turn tool observations."""
    if node.node_type == NodeType.TABLE:
        md = node.metadata.get("markdown") or node.text
        cap = node.metadata.get("caption", "")
        return f"[{node.node_id} | TABLE | {node.paper_id}] Caption: {cap}\n{md[:1200]}"
    if node.node_type == NodeType.FIGURE:
        cap = node.metadata.get("caption", "")
        vec = node.metadata.get("vector_texts", "")
        vec_part = f" | VectorText: {vec[:300]}" if vec else ""
        return f"[{node.node_id} | FIGURE | {node.paper_id}] Caption: {cap}{vec_part}"
    if node.node_type == NodeType.EQUATION:
        return f"[{node.node_id} | EQUATION | {node.paper_id}] {node.metadata.get('latex_math', node.text)}"
    return f"[{node.node_id} | {node.node_type.value} | {node.paper_id}] {node.title}: {node.text[:800]}"


class GraphToolSuite:
    """Implements the 5 heterogeneous graph exploration and multimodal inspection tools."""

    def __init__(
        self,
        graph: SciHeteroGraph,
        retriever: HybridNodeRetriever | None = None,
        vlm_client: BaseVLMClient | None = None,
        tool_costs: dict[str, float] | None = None,
        table_timeout_sec: float = 2.0,
    ) -> None:
        self.graph = graph
        self.retriever = retriever or HybridNodeRetriever(graph)
        self.vlm_client = vlm_client or MockVLMClient()
        self.tool_costs = dict(DEFAULT_TOOL_COSTS)
        if tool_costs:
            self.tool_costs.update(tool_costs)
        self.table_timeout_sec = table_timeout_sec

    def get_cost(self, tool_name: str) -> float:
        return float(self.tool_costs.get(tool_name, 0.05))

    def search_nodes(
        self,
        query: str,
        top_k: int = 5,
        node_types: list[str] | None = None,
        paper_id: str | None = None,
    ) -> ToolResult:
        """Hybrid search across PAPER, PARAGRAPH, TABLE, FIGURE, EQUATION, and BENCHMARK nodes."""
        cost = self.get_cost("search_nodes")
        hits = self.retriever.search(query=query, top_k=int(top_k), node_types=node_types, paper_id=paper_id)
        if not hits:
            return ToolResult(
                ok=True,
                tool_name="search_nodes",
                observation=("No matching nodes found. " +
                             ("Retry without paper_id or broaden node_types filters." if paper_id or node_types else "Try broader query terms.")),
                accessed_nodes=[],
                cost=cost,
                meta={"num_hits": 0},
            )
        lines = []
        for h in hits:
            line = f"- {h['node_id']} ({h['node_type']}, paper={h['paper_id']}, score={h['score']}): {h['snippet']}"
            node = self.graph.get_node(h["node_id"])
            if node is not None and node.node_type == NodeType.TABLE:
                df = grid_to_dataframe(node.metadata.get("parsed_grid") or [])
                line += f"\ncolumns={list(df.columns)}\npreview (first 2 rows):\n{df.head(2).to_string(index=False)[:900]}"
            lines.append(line)
        return ToolResult(
            ok=True,
            tool_name="search_nodes",
            observation="\n".join(lines),
            accessed_nodes=[h["node_id"] for h in hits],
            cost=cost,
            meta={"num_hits": len(hits)},
        )

    def jump_ref(self, node_id: str, direction: str = "both") -> ToolResult:
        """Follow REFERS_TO / REFERENCED_BY / NEXT structural links around `node_id`."""
        cost = self.get_cost("jump_ref")
        node = self.graph.get_node(node_id)
        if node is None:
            return ToolResult(
                ok=False,
                tool_name="jump_ref",
                observation=f"Error: node_id '{node_id}' does not exist.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "missing_node"},
            )

        refs = self.graph.get_refs(node_id, direction=direction)
        seq = self.graph.get_neighbors_seq(node_id)
        accessed: list[str] = [node_id]
        lines: list[str] = [f"Anchor: {_format_node_brief(node)}"]

        for edge, target in refs["refers_to"]:
            accessed.append(target.node_id)
            ctx = edge.metadata.get("context_sentence", "")
            lines.append(f"REFERS_TO -> {_format_node_brief(target)} (Context: {ctx})")

        for edge, src_node in refs["referenced_by"]:
            accessed.append(src_node.node_id)
            ctx = edge.metadata.get("context_sentence", "")
            lines.append(f"REFERENCED_BY <- {_format_node_brief(src_node)} (Mention: {ctx})")

        for prev_n in seq["prev"]:
            accessed.append(prev_n.node_id)
            lines.append(f"PREV_PARAGRAPH <- {_format_node_brief(prev_n)}")

        for next_n in seq["next"]:
            accessed.append(next_n.node_id)
            lines.append(f"NEXT_PARAGRAPH -> {_format_node_brief(next_n)}")

        # Deduplicate accessed preserving order
        dedup_accessed = list(dict.fromkeys(accessed))
        return ToolResult(
            ok=True,
            tool_name="jump_ref",
            observation="\n".join(lines),
            accessed_nodes=dedup_accessed,
            cost=cost,
            meta={
                "refers_to": len(refs["refers_to"]),
                "referenced_by": len(refs["referenced_by"]),
            },
        )

    def expand_graph(self, node_id: str, relation: str = "all") -> ToolResult:
        """Follow cross-paper CITES/CITED_BY and 2-hop BENCHMARK hub links."""
        cost = self.get_cost("expand_graph")
        node = self.graph.get_node(node_id)
        if node is None:
            return ToolResult(
                ok=False,
                tool_name="expand_graph",
                observation=f"Error: node_id '{node_id}' does not exist.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "missing_node"},
            )

        accessed: list[str] = [node_id]
        lines: list[str] = [f"Expanding cross-paper links from {node_id}:"]

        if relation in ("all", "citations", "cites"):
            cit = self.graph.expand_citations(node_id)
            for edge, dst_node in cit["cites"]:
                accessed.append(dst_node.node_id)
                lines.append(f"CITES -> [{dst_node.node_id}] {dst_node.title} (key={edge.metadata.get('cite_key', '')})")
            for edge, src_node in cit["cited_by"]:
                accessed.append(src_node.node_id)
                lines.append(f"CITED_BY <- [{src_node.node_id}] ({src_node.paper_id}): {src_node.text[:200]}")

        if relation in ("all", "benchmark", "evaluates_on"):
            hub_info = self.graph.expand_benchmark_hub(node_id)
            for hub in hub_info["hubs"]:
                accessed.append(hub.node_id)
                lines.append(f"BENCHMARK_HUB: [{hub.node_id}] {hub.title}")
            for peer in hub_info["peer_nodes"]:
                accessed.append(peer.node_id)
                lines.append(f"PEER_ON_SAME_BENCHMARK -> {_format_node_brief(peer)}")

        if len(lines) == 1:
            lines.append("No cross-paper citations or benchmark hub peers found.")

        return ToolResult(
            ok=True,
            tool_name="expand_graph",
            observation="\n".join(lines),
            accessed_nodes=list(dict.fromkeys(accessed)),
            cost=cost,
            meta={"relation": relation},
        )

    def query_table_python(self, table_node_id: str, python_code: str) -> ToolResult:
        """Execute safe Python/pandas computation on a TABLE node's structured 2D grid."""
        cost = self.get_cost("query_table_python")
        node = self.graph.get_node(table_node_id)
        if node is None:
            return ToolResult(
                ok=False,
                tool_name="query_table_python",
                observation=f"Error: table_node_id '{table_node_id}' does not exist.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "missing_node"},
            )
        if node.node_type != NodeType.TABLE:
            return ToolResult(
                ok=False,
                tool_name="query_table_python",
                observation=f"Error: node '{table_node_id}' is {node.node_type.value}, expected TABLE.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "wrong_node_type"},
            )

        grid = node.metadata.get("parsed_grid", [])
        if not grid:
            return ToolResult(
                ok=False,
                tool_name="query_table_python",
                observation=f"Table '{table_node_id}' has no structured grid. Raw text:\n{node.text}",
                accessed_nodes=[table_node_id],
                cost=cost,
                meta={"empty_grid": True},
            )

        exec_out = run_table_python(grid, python_code, timeout_sec=self.table_timeout_sec)
        if not exec_out["ok"]:
            df = grid_to_dataframe(grid)
            preview = f"columns={list(df.columns)} | dtypes={df.dtypes.astype(str).to_dict()}\ndf.head(3):\n{df.head(3).to_string(index=False)[:1200]}"
            return ToolResult(
                ok=False,
                tool_name="query_table_python",
                observation=f"Table Python execution error: {exec_out['error']}\n{preview}",
                accessed_nodes=[table_node_id],
                cost=cost,
                meta={"error": exec_out["error"], "columns": list(df.columns),
                      "dtypes": df.dtypes.astype(str).to_dict(), "head": df.head(3).to_dict(orient="records")},
            )

        obs_parts = [f"Table [{table_node_id}] columns={exec_out['columns']}"]
        if exec_out["stdout"]:
            obs_parts.append(f"stdout: {exec_out['stdout']}")
        if exec_out["result"] is not None:
            obs_parts.append(f"result: {json.dumps(exec_out['result'], ensure_ascii=False)}")
        return ToolResult(
            ok=True,
            tool_name="query_table_python",
            observation="\n".join(obs_parts),
            accessed_nodes=[table_node_id],
            cost=cost,
            meta={"result": exec_out["result"]},
        )

    def inspect_figure_vlm(self, figure_node_id: str, question: str) -> ToolResult:
        """High-cost visual tool invoking cached VLM reader on a FIGURE node."""
        cost = self.get_cost("inspect_figure_vlm")
        node = self.graph.get_node(figure_node_id)
        if node is None:
            return ToolResult(
                ok=False,
                tool_name="inspect_figure_vlm",
                observation=f"Error: figure_node_id '{figure_node_id}' does not exist.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "missing_node"},
            )
        if node.node_type != NodeType.FIGURE:
            return ToolResult(
                ok=False,
                tool_name="inspect_figure_vlm",
                observation=f"Error: node '{figure_node_id}' is {node.node_type.value}, expected FIGURE.",
                accessed_nodes=[],
                cost=cost,
                meta={"error": "wrong_node_type"},
            )

        image_paths = list(node.metadata.get("image_paths", []))
        caption = str(node.metadata.get("caption", node.text))
        try:
            answer = self.vlm_client.inspect_figure(image_paths=image_paths, caption=caption, query=question)
        except (requests.RequestException, TimeoutError) as exc:
            answer = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if isinstance(answer, dict) and answer.get("ok") is False:
            return ToolResult(ok=False, tool_name="inspect_figure_vlm",
                              observation=f"VLM inspection failed: {answer.get('error')}",
                              accessed_nodes=[figure_node_id], cost=cost, meta=answer)
        return ToolResult(
            ok=True,
            tool_name="inspect_figure_vlm",
            observation=f"VLM inspection of [{figure_node_id}]: {answer}",
            accessed_nodes=[figure_node_id],
            cost=cost,
            meta={"image_paths": image_paths},
        )

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch a named tool call with arguments dict."""
        try:
            if tool_name == "search_nodes":
                return self.search_nodes(
                    query=str(arguments["query"]),
                    top_k=int(arguments.get("top_k", 5)),
                    node_types=arguments.get("node_types"),
                    paper_id=arguments.get("paper_id"),
                )
            if tool_name == "jump_ref":
                return self.jump_ref(
                    node_id=str(arguments["node_id"]),
                    direction=str(arguments.get("direction", "both")),
                )
            if tool_name == "expand_graph":
                return self.expand_graph(
                    node_id=str(arguments["node_id"]),
                    relation=str(arguments.get("relation", "all")),
                )
            if tool_name == "query_table_python":
                return self.query_table_python(
                    table_node_id=str(arguments["table_node_id"]),
                    python_code=str(arguments["python_code"]),
                )
            if tool_name == "inspect_figure_vlm":
                return self.inspect_figure_vlm(
                    figure_node_id=str(arguments["figure_node_id"]),
                    question=str(arguments["question"]),
                )
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                observation=f"Unknown tool '{tool_name}'.",
                cost=0.05,
                meta={"error": "unknown_tool"},
            )
        except (requests.RequestException, TimeoutError) as exc:
            return ToolResult(ok=False, tool_name=tool_name,
                              observation=f"Tool request failed: {type(exc).__name__}: {exc}",
                              cost=self.get_cost(tool_name), meta={"error": "network_error"})
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                observation=f"Invalid arguments for '{tool_name}': {exc}",
                cost=self.get_cost(tool_name),
                meta={"error": "invalid_arguments"},
            )

    @staticmethod
    def get_openai_tool_schemas() -> list[dict[str, Any]]:
        """Return OpenAI function-calling JSON schemas for all 5 graph tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_nodes",
                    "description": "Low-cost hybrid search over paper, paragraph, table, figure, equation, and benchmark nodes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query keywords."},
                            "top_k": {"type": "integer", "description": "Number of hits to return (default 5)."},
                            "node_types": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional filter among PAPER, PARAGRAPH, TABLE, FIGURE, EQUATION, BENCHMARK.",
                            },
                            "paper_id": {"type": "string", "description": "Optional paper_id scope filter."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "jump_ref",
                    "description": "Low-cost structural jump along REFERS_TO, REFERENCED_BY, and NEXT paragraph links.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "string", "description": "Source graph node ID."},
                            "direction": {
                                "type": "string",
                                "enum": ["both", "outgoing", "incoming"],
                                "description": "Direction of REFERS_TO links to follow.",
                            },
                        },
                        "required": ["node_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "expand_graph",
                    "description": "Low-cost cross-paper expansion via CITES/CITED_BY and 2-hop BENCHMARK hubs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "string", "description": "Source node ID (PAPER, PARAGRAPH, TABLE, FIGURE, or BENCHMARK)."},
                            "relation": {
                                "type": "string",
                                "enum": ["all", "citations", "benchmark"],
                                "description": "Cross-paper relation type to expand.",
                            },
                        },
                        "required": ["node_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_table_python",
                    "description": "Low-cost deterministic Python/pandas execution on a TABLE node's structured DataFrame `df`. Prefer over VLM whenever tabular numbers suffice.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table_node_id": {"type": "string", "description": "Target TABLE node ID."},
                            "python_code": {"type": "string", "description": "Safe Python code operating on DataFrame `df` and setting `result` or printing output."},
                        },
                        "required": ["table_node_id", "python_code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_figure_vlm",
                    "description": "High-cost VLM visual reader for a FIGURE node. Invoke selectively only when plot curves, bar heights, or visual trends cannot be resolved from text/tables.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "figure_node_id": {"type": "string", "description": "Target FIGURE node ID."},
                            "question": {"type": "string", "description": "Focused visual question to answer from the figure."},
                        },
                        "required": ["figure_node_id", "question"],
                    },
                },
            },
        ]
