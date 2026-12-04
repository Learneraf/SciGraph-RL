"""PDF fallback graph builder producing the same SciHeteroGraph schema when LaTeX source is unavailable."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .latex_builder import DEFAULT_BENCHMARK_HUBS
from .schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from .store import SciHeteroGraph

try:
    import fitz  # type: ignore
except ImportError:  # pragma: no cover - optional extra
    fitz = None


class PDFFallbackGraphBuilder:
    """Build a SciHeteroGraph from standalone PDFs via PyMuPDF + optional VLM figure/table parsing."""

    def __init__(
        self,
        benchmark_hubs: dict[str, list[str]] | None = None,
        page_vlm_parser: Callable[[Path, int], dict[str, Any]] | None = None,
    ) -> None:
        self.benchmark_hubs = benchmark_hubs or DEFAULT_BENCHMARK_HUBS
        self.page_vlm_parser = page_vlm_parser

    def add_pdf(
        self,
        graph: SciHeteroGraph,
        paper_id: str,
        pdf_path: str | Path,
        meta: PaperMeta | None = None,
        rendered_dir: str | Path | None = None,
    ) -> list[GraphNode]:
        """Parse a PDF into PAPER, PARAGRAPH, FIGURE, TABLE, and REFERS_TO edges."""
        if fitz is None:
            raise RuntimeError(
                "PyMuPDF (`fitz`) is required for PDFFallbackGraphBuilder. Install optional extra `pip install pymupdf`."
            )

        ppath = Path(pdf_path)
        if not ppath.exists():
            raise FileNotFoundError(f"PDF not found: {ppath}")

        doc = fitz.open(str(ppath))
        title = meta.title if meta and meta.title else ppath.stem
        meta = meta or PaperMeta(paper_id=paper_id, title=title)
        graph.add_paper_meta(meta)

        paper_node_id = f"{paper_id}::paper"
        paper_node = GraphNode(
            node_id=paper_node_id,
            node_type=NodeType.PAPER,
            paper_id=paper_id,
            title=meta.title,
            text=meta.abstract,
            metadata={"pdf_path": str(ppath.resolve())},
        )
        graph.add_node(paper_node)
        created: list[GraphNode] = [paper_node]

        out_dir = Path(rendered_dir) if rendered_dir else ppath.parent / f"{paper_id}_pages"
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_targets: dict[str, str] = {}
        prev_para_id: str | None = None
        para_idx = 0
        pending_refs: list[tuple[str, str, str]] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text").strip()
            page_img_path = out_dir / f"page_{page_num + 1}.png"
            pix = page.get_pixmap(dpi=150)
            pix.save(str(page_img_path))

            # Optional VLM structured extraction hook for figures/tables on the rendered page
            if self.page_vlm_parser is not None:
                parsed = self.page_vlm_parser(page_img_path, page_num + 1)
                for fig in parsed.get("figures", []):
                    label = fig.get("label", f"fig:{fig.get('number', page_num + 1)}")
                    node_id = f"{paper_id}::{label}"
                    fnode = GraphNode(
                        node_id=node_id,
                        node_type=NodeType.FIGURE,
                        paper_id=paper_id,
                        title=f"Figure ({label})",
                        text=fig.get("caption", ""),
                        metadata={
                            "label": label,
                            "caption": fig.get("caption", ""),
                            "image_paths": [fig.get("crop_path", str(page_img_path))],
                        },
                    )
                    graph.add_node(fnode)
                    graph.add_edge(GraphEdge(src=paper_node_id, dst=node_id, edge_type=EdgeType.CONTAINS))
                    ref_targets[f"fig_{fig.get('number', '')}"] = node_id
                    created.append(fnode)

                for tab in parsed.get("tables", []):
                    label = tab.get("label", f"tab:{tab.get('number', page_num + 1)}")
                    node_id = f"{paper_id}::{label}"
                    tnode = GraphNode(
                        node_id=node_id,
                        node_type=NodeType.TABLE,
                        paper_id=paper_id,
                        title=f"Table ({label})",
                        text=f"{tab.get('caption', '')}\n{tab.get('markdown', '')}".strip(),
                        metadata={
                            "label": label,
                            "caption": tab.get("caption", ""),
                            "parsed_grid": tab.get("rows", []),
                            "markdown": tab.get("markdown", ""),
                        },
                    )
                    graph.add_node(tnode)
                    graph.add_edge(GraphEdge(src=paper_node_id, dst=node_id, edge_type=EdgeType.CONTAINS))
                    ref_targets[f"tab_{tab.get('number', '')}"] = node_id
                    created.append(tnode)

            for block in [b.strip() for b in re.split(r"\n\s*\n+", page_text) if b.strip()]:
                para_idx += 1
                pid = f"{paper_id}::p:{para_idx}"
                pnode = GraphNode(
                    node_id=pid,
                    node_type=NodeType.PARAGRAPH,
                    paper_id=paper_id,
                    title=f"Page {page_num + 1} [¶{para_idx}]",
                    text=re.sub(r"\s+", " ", block),
                    metadata={"page": page_num + 1},
                )
                graph.add_node(pnode)
                graph.add_edge(GraphEdge(src=paper_node_id, dst=pid, edge_type=EdgeType.CONTAINS))
                if prev_para_id is not None:
                    graph.add_edge(GraphEdge(src=prev_para_id, dst=pid, edge_type=EdgeType.NEXT))
                prev_para_id = pid
                created.append(pnode)

                for m in re.finditer(r"\b(?:Fig(?:ure)?\.?)\s*(\d+)", pnode.text):
                    pending_refs.append((pid, f"fig_{m.group(1)}", m.group(0)))
                for m in re.finditer(r"\bTable\s*(\d+)", pnode.text):
                    pending_refs.append((pid, f"tab_{m.group(1)}", m.group(0)))

        doc.close()

        for pid, key, surface in pending_refs:
            dst = ref_targets.get(key)
            if dst:
                graph.add_edge(
                    GraphEdge(src=pid, dst=dst, edge_type=EdgeType.REFERS_TO, metadata={"surface": surface})
                )
        return created
