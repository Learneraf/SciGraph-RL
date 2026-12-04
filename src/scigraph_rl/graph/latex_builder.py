"""Zero-LLM LaTeX native heterogeneous graph builder for arXiv source directories."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Iterable

from .schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from .store import SciHeteroGraph

try:
    import fitz  # type: ignore
except ImportError:  # pragma: no cover - optional extra
    fitz = None

try:
    from rapidfuzz import fuzz as _rapidfuzz  # type: ignore
except ImportError:  # pragma: no cover - optional extra
    _rapidfuzz = None


DEFAULT_BENCHMARK_HUBS: dict[str, list[str]] = {
    "RouterBench": ["RouterBench", "routerbench", "router bench"],
    "MT-Bench": ["MT-Bench", "MTBench", "mt-bench"],
    "MMLU": ["MMLU"],
    "GSM8K": ["GSM8K"],
    "BRIGHT": ["BRIGHT"],
    "BEIR": ["BEIR"],
    "MTEB": ["MTEB"],
    "SWE-bench": ["SWE-bench", "SWE-Bench", "SWEbench"],
    "M3SciQA": ["M3SciQA"],
    "PaperScope": ["PaperScope"],
}

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".pdf", ".eps")


def _strip_latex_comments(text: str) -> str:
    """Remove TeX comments (%) while preserving escaped percentage signs (\\%)."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        out_chars: list[str] = []
        escaped = False
        for ch in line:
            if escaped:
                out_chars.append(ch)
                escaped = False
                continue
            if ch == "\\":
                out_chars.append(ch)
                escaped = True
                continue
            if ch == "%":
                break
            out_chars.append(ch)
        cleaned_lines.append("".join(out_chars))
    return "\n".join(cleaned_lines)


def _extract_braced(text: str, start_brace_idx: int) -> tuple[str, int]:
    """Extract balanced {...} content starting at start_brace_idx. Returns (content, index_after_closing_brace)."""
    if start_brace_idx >= len(text) or text[start_brace_idx] != "{":
        return "", start_brace_idx
    depth = 0
    i = start_brace_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace_idx + 1 : i], i + 1
        i += 1
    return text[start_brace_idx + 1 :], len(text)


def _extract_command_arg(text: str, cmd_name: str) -> str | None:
    """Find first \\cmd{...} (with balanced braces) and return its inner text."""
    pattern = re.compile(rf"\\{re.escape(cmd_name)}\s*\{{")
    match = pattern.search(text)
    if not match:
        return None
    brace_pos = match.end() - 1
    inner, _ = _extract_braced(text, brace_pos)
    return _clean_latex_inline(inner)


def _clean_latex_inline(text: str) -> str:
    """Clean formatting macros inside text/cells/captions while preserving meaningful content."""
    s = text.strip()
    # Iteratively unwrap formatting wrappers like \textbf{...}, \underline{...}, \emph{...}, \textit{...}
    unwrap_re = re.compile(r"\\(?:textbf|textit|emph|underline|text|mathrm|mathit|mathbf)\s*\{")
    for _ in range(4):
        match = unwrap_re.search(s)
        if not match:
            break
        brace_idx = match.end() - 1
        inner, end_idx = _extract_braced(s, brace_idx)
        s = s[: match.start()] + inner + s[end_idx:]
    # Strip layout/color macros
    s = re.sub(r"\\textcolor\s*\{[^}]*\}\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\color\s*\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:bigstrut|centering|smallskip|medskip|bigskip|hfill|tiny|small|footnotesize|scriptsize)\b", "", s)
    s = s.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("~", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_title(title: str) -> str:
    """Normalize a paper title for fuzzy citation linking."""
    cleaned = _clean_latex_inline(title)
    cleaned = re.sub(r"[{}]", "", cleaned).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _title_similarity(a: str, b: str) -> float:
    """Return title similarity in [0, 1]. Uses rapidfuzz if available, else difflib."""
    na, nb = _normalize_title(a), _normalize_title(b)
    if not na or not nb:
        return 0.0
    if _rapidfuzz is not None:
        return float(_rapidfuzz.ratio(na, nb)) / 100.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _split_row_cells(row_str: str) -> list[str]:
    """Split a LaTeX tabular row by unescaped &."""
    cells: list[str] = []
    cur: list[str] = []
    escaped = False
    depth = 0
    for ch in row_str:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "{":
            depth += 1
            cur.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "&" and depth == 0:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    cells.append("".join(cur).strip())
    return cells


def _parse_tabular(tabular_body: str) -> tuple[list[list[str]], str, list[tuple[int, int]]]:
    """Parse \\begin{tabular}{...} body into 2D grid rows, markdown, and bold cell coordinates."""
    # Drop column alignment spec {...}
    s = tabular_body.lstrip()
    if s.startswith("{"):
        _, end_spec = _extract_braced(s, 0)
        s = s[end_spec:]
    # Remove horizontal rule macros
    s = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}|(?:cmidrule|cline)(?:\([^)]*\))?\{[^}]*\})", "", s)
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", s)

    rows: list[list[str]] = []
    bold_cells: list[tuple[int, int]] = []
    for raw_row in raw_rows:
        stripped = raw_row.strip()
        if not stripped:
            continue
        raw_cells = _split_row_cells(stripped)
        row_cells: list[str] = []
        col_idx = 0
        for cell in raw_cells:
            # Handle \multicolumn{n}{align}{content}
            mc_match = re.match(r"\\multicolumn\s*\{(\d+)\}\s*\{[^}]*\}\s*\{", cell)
            if mc_match:
                span = max(1, int(mc_match.group(1)))
                brace_start = mc_match.end() - 1
                inner, _ = _extract_braced(cell, brace_start)
                is_bold = "\\textbf" in inner or "\\mathbf" in inner
                cleaned_val = _clean_latex_inline(inner)
                row_cells.append(cleaned_val)
                if is_bold:
                    bold_cells.append((len(rows), col_idx))
                for _ in range(span - 1):
                    row_cells.append("")
                col_idx += span
                continue

            # Handle \multirow{n}[vpos]{width}{content}
            mr_match = re.match(r"\\multirow\s*\{[^}]*\}\s*(?:\[[^\]]*\])?\s*\{[^}]*\}\s*\{", cell)
            if mr_match:
                brace_start = mr_match.end() - 1
                inner, _ = _extract_braced(cell, brace_start)
                cell_content = inner
            else:
                cell_content = cell

            is_bold = "\\textbf" in cell_content or "\\mathbf" in cell_content
            cleaned_val = _clean_latex_inline(cell_content)
            row_cells.append(cleaned_val)
            if is_bold:
                bold_cells.append((len(rows), col_idx))
            col_idx += 1

        if any(c != "" for c in row_cells):
            rows.append(row_cells)

    if not rows:
        return [], "", []

    max_cols = max(len(r) for r in rows)
    normalized_rows = [r + [""] * (max_cols - len(r)) for r in rows]

    md_lines = [
        "| " + " | ".join(normalized_rows[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in normalized_rows[1:]:
        md_lines.append("| " + " | ".join(r) + " |")
    return normalized_rows, "\n".join(md_lines), bold_cells


def _extract_vector_text_from_pdf(pdf_path: Path) -> str:
    """Extract embedded text labels from a vector PDF figure using PyMuPDF if installed."""
    if fitz is None or not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        return ""
    try:  # pragma: no cover - requires optional pymupdf
        doc = fitz.open(str(pdf_path))
        chunks = [page.get_text("text").strip() for page in doc]
        doc.close()
        return re.sub(r"\s+", " ", " ".join(c for c in chunks if c)).strip()
    except Exception:
        return ""


class LatexGraphBuilder:
    """Build a SciHeteroGraph directly from arXiv LaTeX source directories without LLM hallucinations."""

    def __init__(
        self,
        min_chars: int = 250,
        max_chars: int = 1400,
        benchmark_hubs: dict[str, list[str]] | None = None,
        title_similarity_threshold: float = 0.90,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.benchmark_hubs = benchmark_hubs or DEFAULT_BENCHMARK_HUBS
        self.title_similarity_threshold = title_similarity_threshold
        self._paper_citations: dict[str, list[tuple[str, str, dict[str, str]]]] = {}
        self._bib_maps: dict[str, dict[str, dict[str, str]]] = {}

    def find_main_tex(self, paper_dir: Path) -> Path:
        """Locate the main .tex entrypoint containing \\documentclass and \\begin{document}."""
        tex_files = sorted(paper_dir.rglob("*.tex"))
        if not tex_files:
            raise FileNotFoundError(f"No .tex files found under {paper_dir}")
        for path in tex_files:
            content = path.read_text(encoding="utf-8", errors="ignore")
            if "\\documentclass" in content and "\\begin{document}" in content:
                return path
        for path in tex_files:
            content = path.read_text(encoding="utf-8", errors="ignore")
            if "\\begin{document}" in content:
                return path
        return tex_files[0]

    def flatten_tex(self, tex_path: Path, base_dir: Path | None = None, visited: set[Path] | None = None) -> str:
        """Recursively resolve \\input{...} and \\include{...}, stripping TeX comments."""
        base_dir = base_dir or tex_path.parent
        visited = visited or set()
        resolved = tex_path.resolve()
        if resolved in visited or not resolved.exists():
            return ""
        visited.add(resolved)

        raw = _strip_latex_comments(resolved.read_text(encoding="utf-8", errors="ignore"))

        def _replace_include(match: re.Match[str]) -> str:
            rel = match.group(1).strip()
            candidates = [base_dir / rel, tex_path.parent / rel]
            if not rel.endswith(".tex"):
                candidates.extend([base_dir / f"{rel}.tex", tex_path.parent / f"{rel}.tex"])
            for cand in candidates:
                if cand.exists() and cand.is_file():
                    return self.flatten_tex(cand, base_dir=base_dir, visited=visited)
            return ""

        return re.sub(r"\\(?:input|include)\s*\{([^}]+)\}", _replace_include, raw)

    def _parse_bib_entries(self, paper_dir: Path) -> dict[str, dict[str, str]]:
        """Parse .bib and .bbl files into {cite_key: {'title': ..., 'arxiv_id': ...}}."""
        entries: dict[str, dict[str, str]] = {}

        # Parse .bib files
        for bib_path in sorted(paper_dir.rglob("*.bib")):
            content = bib_path.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", content):
                key = match.group(1).strip()
                body, _ = _extract_braced(content, match.start() + content[match.start() :].find("{"))
                title_m = re.search(r"\btitle\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\")", body, re.I)
                title = (title_m.group(1) or title_m.group(2)) if title_m else ""
                arxiv_m = re.search(r"(?:arXiv[:\s]*|eprint\s*=\s*[\{\"']?)(\d{4}\.\d{4,5})", body, re.I)
                entries[key] = {
                    "title": _clean_latex_inline(title),
                    "arxiv_id": arxiv_m.group(1) if arxiv_m else "",
                }

        # Parse .bbl files
        for bbl_path in sorted(paper_dir.rglob("*.bbl")):
            content = _strip_latex_comments(bbl_path.read_text(encoding="utf-8", errors="ignore"))
            parts = re.split(r"\\bibitem(?:\[[^\]]*\])?\s*\{([^}]+)\}", content)
            for idx in range(1, len(parts) - 1, 2):
                key = parts[idx].strip()
                body = parts[idx + 1]
                arxiv_m = re.search(r"(\d{4}\.\d{4,5})", body)
                # Prefer \newblock title or quoted/italicized segment
                title = ""
                nb_parts = [p.strip() for p in body.split("\\newblock") if p.strip()]
                if len(nb_parts) >= 2:
                    title = nb_parts[1]
                elif nb_parts:
                    title = nb_parts[0]
                entries.setdefault(
                    key,
                    {
                        "title": _clean_latex_inline(title),
                        "arxiv_id": arxiv_m.group(1) if arxiv_m else "",
                    },
                )
        return entries

    def _resolve_image_paths(self, block: str, paper_dir: Path) -> list[str]:
        """Resolve all \\includegraphics paths within a figure block."""
        paths: list[str] = []
        for match in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}", block):
            rel = match.group(1).strip()
            candidates: list[Path] = [paper_dir / rel]
            if Path(rel).suffix == "":
                candidates.extend(paper_dir / f"{rel}{ext}" for ext in IMAGE_EXTENSIONS)
            resolved_path: Path | None = None
            for cand in candidates:
                if cand.exists():
                    resolved_path = cand.resolve()
                    break
            if resolved_path is None:
                # Fallback recursive basename match
                target_stem = Path(rel).stem
                for found in paper_dir.rglob("*"):
                    if found.is_file() and found.stem == target_stem and found.suffix.lower() in IMAGE_EXTENSIONS:
                        resolved_path = found.resolve()
                        break
            paths.append(str(resolved_path) if resolved_path is not None else str((paper_dir / rel)))
        return paths

    def _match_benchmarks(self, *texts: str) -> list[str]:
        """Identify canonical BENCHMARK Hub names mentioned in captions/headers/vector labels."""
        joined = " ".join(t for t in texts if t)
        if not joined:
            return []
        matched: list[str] = []
        for canonical, aliases in self.benchmark_hubs.items():
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", joined, flags=re.IGNORECASE):
                    matched.append(canonical)
                    break
        return matched

    def _ensure_benchmark_hub(self, graph: SciHeteroGraph, benchmark_name: str) -> str:
        hub_id = f"bench::{benchmark_name}"
        if not graph.has_node(hub_id):
            graph.add_node(
                GraphNode(
                    node_id=hub_id,
                    node_type=NodeType.BENCHMARK,
                    paper_id="GLOBAL",
                    title=benchmark_name,
                    text=f"Canonical benchmark hub node for {benchmark_name}.",
                    metadata={"benchmark_name": benchmark_name},
                )
            )
        return hub_id

    def _split_into_chunks(self, text: str) -> list[str]:
        """Split section body into paragraph chunks while keeping \\ref/\\cite sentences intact."""
        raw_paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        chunks: list[str] = []
        buf = ""
        for para in raw_paras:
            if not buf:
                buf = para
            elif len(buf) < self.min_chars and len(buf) + 1 + len(para) <= self.max_chars:
                buf = f"{buf} {para}"
            else:
                chunks.append(buf)
                buf = para
        if buf:
            chunks.append(buf)
        return chunks

    def add_paper_from_dir(
        self,
        graph: SciHeteroGraph,
        paper_id: str,
        paper_dir: str | Path,
        meta: PaperMeta | None = None,
    ) -> list[GraphNode]:
        """Parse one LaTeX paper directory into nodes & intra-paper edges in `graph`."""
        pdir = Path(paper_dir)
        main_tex = self.find_main_tex(pdir)
        flat_tex = self.flatten_tex(main_tex, base_dir=pdir)

        body = flat_tex
        doc_match = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", flat_tex, flags=re.DOTALL)
        if doc_match:
            body = doc_match.group(1)

        # Extract metadata fallbacks from TeX if PaperMeta not fully supplied
        title_from_tex = _extract_command_arg(flat_tex, "title") or paper_id
        abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.DOTALL)
        abstract_from_tex = _clean_latex_inline(abs_match.group(1)) if abs_match else ""
        if meta is None:
            meta = PaperMeta(
                paper_id=paper_id,
                title=title_from_tex,
                abstract=abstract_from_tex,
                arxiv_id=paper_id if re.match(r"^\d{4}\.\d{4,5}$", paper_id) else None,
            )
        else:
            if not meta.title:
                meta.title = title_from_tex
            if not meta.abstract:
                meta.abstract = abstract_from_tex
        graph.add_paper_meta(meta)

        paper_node_id = f"{paper_id}::paper"
        paper_node = GraphNode(
            node_id=paper_node_id,
            node_type=NodeType.PAPER,
            paper_id=paper_id,
            title=meta.title,
            text=meta.abstract,
            metadata={"authors": meta.authors, "year": meta.year, "arxiv_id": meta.arxiv_id, "bibtex": meta.bibtex},
        )
        graph.add_node(paper_node)

        label_to_node_id: dict[str, str] = {}
        created_nodes: list[GraphNode] = [paper_node]

        # 1. Extract Table environments and strip from body stream
        table_idx = 0

        def _extract_table(match: re.Match[str]) -> str:
            nonlocal table_idx
            table_idx += 1
            block = match.group(0)
            outer_block = re.sub(r"\\begin\{subtable\*?\}.*?\\end\{subtable\*?\}", "", block, flags=re.DOTALL)
            label_m = re.search(r"\\label\s*\{([^}]+)\}", outer_block) or re.search(r"\\label\s*\{([^}]+)\}", block)
            raw_label = label_m.group(1).strip() if label_m else f"tab:{table_idx}"
            caption = _extract_command_arg(outer_block, "caption") or _extract_command_arg(block, "caption") or f"Table {table_idx}"
            tab_m = re.search(r"\\begin\{tabular\*?\}(.*?)\\end\{tabular\*?\}", block, flags=re.DOTALL)
            rows, md, bold_cells = _parse_tabular(tab_m.group(1)) if tab_m else ([], "", [])
            node_id = f"{paper_id}::{raw_label}"
            tnode = GraphNode(
                node_id=node_id,
                node_type=NodeType.TABLE,
                paper_id=paper_id,
                title=f"Table ({raw_label})",
                text=f"{caption}\n{md}".strip(),
                metadata={
                    "label": raw_label,
                    "caption": caption,
                    "parsed_grid": rows,
                    "markdown": md,
                    "bold_cells": bold_cells,
                    "latex_raw": block,
                },
            )
            graph.add_node(tnode)
            graph.add_edge(GraphEdge(src=paper_node_id, dst=node_id, edge_type=EdgeType.CONTAINS))
            label_to_node_id[raw_label] = node_id
            created_nodes.append(tnode)
            for bname in self._match_benchmarks(caption, md):
                hub_id = self._ensure_benchmark_hub(graph, bname)
                graph.add_edge(GraphEdge(src=node_id, dst=hub_id, edge_type=EdgeType.EVALUATES_ON))
            return f"\n\n[TABLE_REF:{raw_label}]\n\n"

        body_wo_tables = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", _extract_table, body, flags=re.DOTALL)

        # 2. Extract Figure environments
        fig_idx = 0

        def _extract_figure(match: re.Match[str]) -> str:
            nonlocal fig_idx
            fig_idx += 1
            block = match.group(0)
            outer_block = re.sub(r"\\begin\{subfigure\*?\}.*?\\end\{subfigure\*?\}", "", block, flags=re.DOTALL)
            sub_labels = re.findall(r"\\begin\{subfigure\*?\}.*?\\label\s*\{([^}]+)\}", block, flags=re.DOTALL)
            label_m = re.search(r"\\label\s*\{([^}]+)\}", outer_block)
            raw_label = label_m.group(1).strip() if label_m else (sub_labels[0].strip() if sub_labels else f"fig:{fig_idx}")
            caption = _extract_command_arg(outer_block, "caption") or _extract_command_arg(block, "caption") or f"Figure {fig_idx}"
            img_paths = self._resolve_image_paths(block, pdir)
            vector_texts = " ".join(
                vt for vt in (_extract_vector_text_from_pdf(Path(p)) for p in img_paths) if vt
            ).strip()
            node_id = f"{paper_id}::{raw_label}"
            fnode = GraphNode(
                node_id=node_id,
                node_type=NodeType.FIGURE,
                paper_id=paper_id,
                title=f"Figure ({raw_label})",
                text=f"{caption}\n{vector_texts}".strip(),
                metadata={
                    "label": raw_label,
                    "caption": caption,
                    "image_paths": img_paths,
                    "vector_texts": vector_texts,
                    "sub_labels": sub_labels,
                },
            )
            graph.add_node(fnode)
            graph.add_edge(GraphEdge(src=paper_node_id, dst=node_id, edge_type=EdgeType.CONTAINS))
            label_to_node_id[raw_label] = node_id
            for sl in sub_labels:
                label_to_node_id[sl.strip()] = node_id
            created_nodes.append(fnode)
            for bname in self._match_benchmarks(caption, vector_texts):
                hub_id = self._ensure_benchmark_hub(graph, bname)
                graph.add_edge(GraphEdge(src=node_id, dst=hub_id, edge_type=EdgeType.EVALUATES_ON))
            return f"\n\n[FIGURE_REF:{raw_label}]\n\n"

        body_wo_figs = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", _extract_figure, body_wo_tables, flags=re.DOTALL)

        # 3. Extract Equation environments
        eq_idx = 0

        def _extract_equation(match: re.Match[str]) -> str:
            nonlocal eq_idx
            eq_idx += 1
            block = match.group(0)
            inner = match.group(2).strip()
            label_m = re.search(r"\\label\s*\{([^}]+)\}", inner)
            raw_label = label_m.group(1).strip() if label_m else f"eq:{eq_idx}"
            latex_math = re.sub(r"\\label\s*\{[^}]+\}", "", inner).strip()
            node_id = f"{paper_id}::{raw_label}"
            enode = GraphNode(
                node_id=node_id,
                node_type=NodeType.EQUATION,
                paper_id=paper_id,
                title=f"Equation ({raw_label})",
                text=latex_math,
                metadata={"label": raw_label, "latex_math": latex_math},
            )
            graph.add_node(enode)
            graph.add_edge(GraphEdge(src=paper_node_id, dst=node_id, edge_type=EdgeType.CONTAINS))
            label_to_node_id[raw_label] = node_id
            created_nodes.append(enode)
            return f" [EQ_REF:{raw_label}] "

        body_clean = re.sub(
            r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
            _extract_equation,
            body_wo_figs,
            flags=re.DOTALL,
        )

        # Strip abstract block and title/maketitle noise before sectioning
        body_clean = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body_clean, flags=re.DOTALL)
        body_clean = re.sub(r"\\(?:maketitle|bibliography\{[^}]*\}|bibliographystyle\{[^}]*\})", "", body_clean)

        # 4. Split by \section / \subsection / \subsubsection
        sec_pattern = re.compile(r"\\(section|subsection|subsubsection)\*?\{")
        segments: list[tuple[str, str, str]] = []
        matches: list[tuple[int, int, str, str]] = []
        pos = 0
        while True:
            m = sec_pattern.search(body_clean, pos)
            if not m:
                break
            sec_title, end_idx = _extract_braced(body_clean, m.end() - 1)
            matches.append((m.start(), end_idx, m.group(1), _clean_latex_inline(sec_title)))
            pos = end_idx

        if not matches:
            segments.append(("section", "Body", body_clean))
        else:
            if matches[0][0] > 0 and body_clean[: matches[0][0]].strip():
                segments.append(("section", "Introduction/Preamble", body_clean[: matches[0][0]]))
            for i, (_, end_idx, level, sec_title) in enumerate(matches):
                next_start = matches[i + 1][0] if i + 1 < len(matches) else len(body_clean)
                segments.append((level, sec_title, body_clean[end_idx:next_start]))

        bib_map = self._parse_bib_entries(pdir)
        self._bib_maps[paper_id] = bib_map
        self._paper_citations.setdefault(paper_id, [])

        prev_para_id: str | None = None
        para_counter = 0

        for sec_order, (level, sec_title, sec_content) in enumerate(segments, start=1):
            sec_node_id = f"{paper_id}::sec:{sec_order}"
            sec_node = GraphNode(
                node_id=sec_node_id,
                node_type=NodeType.SECTION,
                paper_id=paper_id,
                title=sec_title,
                text=sec_title,
                metadata={"level": level, "order": sec_order},
            )
            graph.add_node(sec_node)
            graph.add_edge(GraphEdge(src=paper_node_id, dst=sec_node_id, edge_type=EdgeType.CONTAINS))
            created_nodes.append(sec_node)

            # Remove placeholder markers before chunking paragraphs
            clean_sec_text = re.sub(r"\[(?:TABLE_REF|FIGURE_REF|EQ_REF):[^\]]+\]", "", sec_content)
            for chunk in self._split_into_chunks(clean_sec_text):
                para_counter += 1
                para_id = f"{paper_id}::p:{para_counter}"
                cleaned_para = _clean_latex_inline(chunk)
                pnode = GraphNode(
                    node_id=para_id,
                    node_type=NodeType.PARAGRAPH,
                    paper_id=paper_id,
                    title=f"{sec_title} [¶{para_counter}]",
                    text=cleaned_para,
                    metadata={"section": sec_title, "order": para_counter, "latex_raw": chunk},
                )
                graph.add_node(pnode)
                graph.add_edge(GraphEdge(src=sec_node_id, dst=para_id, edge_type=EdgeType.CONTAINS))
                if prev_para_id is not None:
                    graph.add_edge(GraphEdge(src=prev_para_id, dst=para_id, edge_type=EdgeType.NEXT))
                prev_para_id = para_id
                created_nodes.append(pnode)

                # Link REFERS_TO from paragraph to Table/Figure/Equation
                for ref_match in re.finditer(r"\\(?:auto|c|C|eq)?ref\s*\{([^}]+)\}", chunk):
                    for target_label in [lbl.strip() for lbl in ref_match.group(1).split(",")]:
                        target_id = label_to_node_id.get(target_label)
                        if target_id:
                            # Record sentence snippet containing the reference
                            sent_snippet = self._extract_sentence_around(cleaned_para, target_label, chunk, ref_match.start())
                            graph.add_edge(
                                GraphEdge(
                                    src=para_id,
                                    dst=target_id,
                                    edge_type=EdgeType.REFERS_TO,
                                    metadata={"label": target_label, "context_sentence": sent_snippet},
                                )
                            )

                # Record \cite keys for cross-paper CITES linking
                for cite_match in re.finditer(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\s*\{([^}]+)\}", chunk):
                    for ckey in [k.strip() for k in cite_match.group(1).split(",") if k.strip()]:
                        bib_info = bib_map.get(ckey, {})
                        self._paper_citations[paper_id].append((para_id, ckey, bib_info))

        return created_nodes

    @staticmethod
    def _extract_sentence_around(cleaned_para: str, label: str, raw_chunk: str, raw_pos: int) -> str:
        """Extract the sentence surrounding a \\ref macro."""
        # Find approximate boundary in raw_chunk, then clean it.
        left = max(raw_chunk.rfind(".", 0, raw_pos), raw_chunk.rfind("\n", 0, raw_pos))
        right = raw_chunk.find(".", raw_pos)
        if right == -1:
            right = len(raw_chunk)
        else:
            right += 1
        snippet = _clean_latex_inline(raw_chunk[left + 1 : right])
        return snippet or cleaned_para[:240]

    def link_cross_paper_citations(self, graph: SciHeteroGraph) -> int:
        """Resolve recorded \\cite keys against all indexed PAPER nodes and create CITES edges."""
        papers = graph.list_papers()
        arxiv_to_paper: dict[str, str] = {}
        for p in papers:
            if p.arxiv_id:
                arxiv_to_paper[p.arxiv_id.strip()] = p.paper_id
            if re.match(r"^\d{4}\.\d{4,5}$", p.paper_id):
                arxiv_to_paper[p.paper_id] = p.paper_id

        linked = 0
        for src_paper_id, cites in self._paper_citations.items():
            for para_id, ckey, bib_info in cites:
                target_paper_id: str | None = None
                bib_arxiv = bib_info.get("arxiv_id", "").strip()
                bib_title = bib_info.get("title", "").strip()

                if bib_arxiv and bib_arxiv in arxiv_to_paper:
                    target_paper_id = arxiv_to_paper[bib_arxiv]
                elif bib_title:
                    best_score = 0.0
                    best_pid: str | None = None
                    for candidate in papers:
                        if candidate.paper_id == src_paper_id:
                            continue
                        score = _title_similarity(bib_title, candidate.title)
                        if score > best_score:
                            best_score = score
                            best_pid = candidate.paper_id
                    if best_pid is not None and best_score >= self.title_similarity_threshold:
                        target_paper_id = best_pid

                if target_paper_id is not None and target_paper_id != src_paper_id:
                    graph.add_edge(
                        GraphEdge(
                            src=para_id,
                            dst=f"{target_paper_id}::paper",
                            edge_type=EdgeType.CITES,
                            metadata={"cite_key": ckey, "cited_title": bib_title or target_paper_id},
                        )
                    )
                    linked += 1
        return linked

    def build_corpus(self, papers: Iterable[tuple[str, str | Path, PaperMeta | None]]) -> SciHeteroGraph:
        """Build a unified cross-paper heterogeneous graph from a sequence of (paper_id, paper_dir, meta)."""
        graph = SciHeteroGraph()
        for paper_id, paper_dir, meta in papers:
            self.add_paper_from_dir(graph, paper_id=paper_id, paper_dir=paper_dir, meta=meta)
        self.link_cross_paper_citations(graph)
        return graph
