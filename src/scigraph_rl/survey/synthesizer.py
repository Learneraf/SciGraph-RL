"""Render verified Markdown survey sections, multimodal evidence cards, and BibTeX from trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scigraph_rl.env.graph_env import TrajectoryRecord
from scigraph_rl.graph.schema import GraphNode, NodeType
from scigraph_rl.graph.store import SciHeteroGraph


@dataclass
class SurveyOutput:
    """Final user-facing output matching the course project deliverables."""

    topic: str
    markdown: str
    evidence_cards: list[dict[str, Any]] = field(default_factory=list)
    bibtex: str = ""
    hallucination_warnings: list[str] = field(default_factory=list)
    cost_summary: dict[str, Any] = field(default_factory=dict)


class SurveySynthesizer:
    """Synthesizes verified trajectories over SciHeteroGraph into Markdown + Evidence Cards + BibTeX."""

    def __init__(self, graph: SciHeteroGraph) -> None:
        self.graph = graph

    def _format_citation_tag(self, node: GraphNode) -> str:
        paper_meta = self.graph.get_paper_meta(node.paper_id)
        short_author = paper_meta.authors[0].split()[-1] if paper_meta and paper_meta.authors else node.paper_id
        year = paper_meta.year if paper_meta and paper_meta.year else ""
        label = node.metadata.get("label") or node.title or node.node_id
        return f"[{short_author} {year} | {node.node_type.value}: {label}]".strip()

    def _build_card(self, node: GraphNode) -> dict[str, Any]:
        refs = self.graph.get_refs(node.node_id, direction="incoming")
        mentions = [edge.metadata.get("context_sentence", "") for edge, _ in refs["referenced_by"]]
        card: dict[str, Any] = {
            "node_id": node.node_id,
            "node_type": node.node_type.value,
            "paper_id": node.paper_id,
            "title": node.title,
            "caption": node.metadata.get("caption", ""),
            "mentions": [m for m in mentions if m],
        }
        if node.node_type == NodeType.FIGURE:
            card["image_paths"] = node.metadata.get("image_paths", [])
        elif node.node_type == NodeType.TABLE:
            card["markdown"] = node.metadata.get("markdown", node.text)
        elif node.node_type == NodeType.EQUATION:
            card["latex_math"] = node.metadata.get("latex_math", node.text)
        else:
            card["snippet"] = node.text[:400]
        return card

    def synthesize(self, topic: str, sections: list[tuple[str, TrajectoryRecord]]) -> SurveyOutput:
        """Assemble sub-topic trajectories into a citation-verified Markdown survey."""
        md_lines: list[str] = [f"# Multimodal Literature Survey: {topic}\n"]
        evidence_cards: list[dict[str, Any]] = []
        seen_card_ids: set[str] = set()
        cited_paper_ids: set[str] = set()
        warnings: list[str] = []

        total_steps = 0
        total_vlm = 0
        total_table = 0
        total_graph = 0
        total_cost = 0.0

        for subtopic, traj in sections:
            total_steps += len(traj.steps)
            total_vlm += traj.vlm_calls
            total_table += traj.table_calls
            total_graph += traj.graph_calls
            total_cost += traj.total_cost

            verified_tags: list[str] = []
            for nid in traj.cited_nodes:
                node = self.graph.get_node(nid)
                if node is None:
                    warnings.append(f"[{subtopic}] Dropped non-existent citation '{nid}'.")
                    continue
                if nid not in traj.visited_nodes:
                    warnings.append(f"[{subtopic}] Dropped unvisited (ungrounded) citation '{nid}'.")
                    continue

                verified_tags.append(self._format_citation_tag(node))
                if node.paper_id != "GLOBAL":
                    cited_paper_ids.add(node.paper_id)
                if nid not in seen_card_ids:
                    evidence_cards.append(self._build_card(node))
                    seen_card_ids.add(nid)

            cite_str = " ".join(verified_tags) if verified_tags else "[No Verified Citations]"
            md_lines.append(f"## {subtopic}\n")
            md_lines.append(f"{traj.final_answer} {cite_str}\n")

        # Cost summary section
        md_lines.append("## Exploration & Cost Trace\n")
        md_lines.append(
            f"- Total MDP Steps: **{total_steps}** (Graph={total_graph}, Table-Code={total_table}, VLM-Figure={total_vlm})\n"
            f"- Total Asymmetric Cost: **{total_cost:.2f}**\n"
            f"- Hallucination/Ungrounded Citations Filtered: **{len(warnings)}**\n"
        )

        # Deduplicated BibTeX block
        bib_entries: list[str] = []
        for pid in sorted(cited_paper_ids):
            meta = self.graph.get_paper_meta(pid)
            if meta is None:
                continue
            if meta.bibtex.strip():
                bib_entries.append(meta.bibtex.strip())
            else:
                authors_str = " and ".join(meta.authors) if meta.authors else "Unknown"
                yr = meta.year or 2024
                bib_entries.append(
                    f"@article{{{pid},\n  title={{{meta.title}}},\n  author={{{authors_str}}},\n  year={{{yr}}}\n}}"
                )

        bibtex_str = "\n\n".join(bib_entries)
        cost_summary = {
            "total_steps": total_steps,
            "graph_calls": total_graph,
            "table_calls": total_table,
            "vlm_calls": total_vlm,
            "total_cost": round(total_cost, 4),
            "verified_cards": len(evidence_cards),
            "filtered_warnings": len(warnings),
        }
        return SurveyOutput(
            topic=topic,
            markdown="\n".join(md_lines),
            evidence_cards=evidence_cards,
            bibtex=bibtex_str,
            hallucination_warnings=warnings,
            cost_summary=cost_summary,
        )
