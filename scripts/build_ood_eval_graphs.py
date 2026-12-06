"""Build leakage-free Out-of-Domain (OOD) evaluation graphs & test splits for M3SciQA (N=50) and PaperScope (N=40)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from scigraph_rl.env.vlm_client import _resolve_repo_path
from scigraph_rl.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.benchmarks.paperscope_loader import DEFAULT_REASONING_SUBTASKS, _extract_doc_ids


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:10]}"


def build_m3sciqa_ood(
    val_jsonl: Path,
    graph_out: Path,
    test_out: Path,
    per_modal: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Build OOD M3SciQA graph over all validation assets and sample 50 balanced test items."""
    raw_rows = [json.loads(line) for line in val_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)

    graph = SciHeteroGraph()
    paper_set: set[str] = set()
    ref_para_counts: dict[str, int] = {}
    row_to_nids: list[tuple[int, str, str]] = []

    def _ensure_paper(pid: str, role_note: str) -> None:
        if pid in paper_set:
            return
        paper_set.add(pid)
        graph.add_paper_meta(PaperMeta(paper_id=pid, title=f"arXiv Paper {pid}", abstract=role_note))
        graph.add_node(
            GraphNode(
                node_id=f"{pid}::paper",
                node_type=NodeType.PAPER,
                paper_id=pid,
                title=f"arXiv Paper {pid}",
                text=f"Scientific paper arXiv:{pid}. {role_note}",
            )
        )

    seen_figs: set[str] = set()
    seen_paras: set[str] = set()
    for idx, row in enumerate(raw_rows):
        anchor_pid = str(row.get("anchor_arxiv_id") or "").strip()
        ref_pid = str(row.get("reference_arxiv_id") or "").strip()
        if not anchor_pid or not ref_pid:
            continue
        _ensure_paper(anchor_pid, "Anchor scientific paper in M3SciQA validation corpus.")
        _ensure_paper(ref_pid, "Referenced supporting paper in M3SciQA validation corpus.")

        modal = str(row.get("modal", "figure")).strip().lower()
        fig_path = str(row.get("figure", "")).strip()
        fig_nid = f"{anchor_pid}::{_stable_id('fig', fig_path or str(idx))}"
        if fig_nid not in seen_figs:
            seen_figs.add(fig_nid)
            graph.add_node(
                GraphNode(
                    node_id=fig_nid,
                    node_type=NodeType.FIGURE,
                    paper_id=anchor_pid,
                    title=f"Visual {Path(fig_path).name if fig_path else idx}",
                    text=f"Anchor {modal} image from paper {anchor_pid} ({row.get('anchor_reasoning_type', '')}).",
                    metadata={
                        "image_paths": [fig_path] if fig_path else [],
                        "caption": f"Anchor {modal} from arXiv:{anchor_pid}",
                        "modal": modal,
                    },
                )
            )
            graph.add_edge(GraphEdge(f"{anchor_pid}::paper", fig_nid, EdgeType.CONTAINS))

        ev_text = str(row.get("evidence_reference") or "").strip()
        para_idx = ref_para_counts.get(ref_pid, 0) + 1
        ref_para_counts[ref_pid] = para_idx
        para_nid = f"{ref_pid}::{_stable_id('ev', ev_text or str(idx))}"
        if para_nid not in seen_paras and ev_text:
            seen_paras.add(para_nid)
            graph.add_node(
                GraphNode(
                    node_id=para_nid,
                    node_type=NodeType.PARAGRAPH,
                    paper_id=ref_pid,
                    title=f"Supporting passage {para_idx}",
                    text=ev_text,
                    metadata={"source_field": "evidence_reference"},
                )
            )
            graph.add_edge(GraphEdge(f"{ref_pid}::paper", para_nid, EdgeType.CONTAINS))

        # Structural citation edge between anchor paper and referenced supporting paper
        graph.add_edge(GraphEdge(f"{anchor_pid}::paper", f"{ref_pid}::paper", EdgeType.CITES, {"source": "m3sciqa_ref"}))
        row_to_nids.append((idx, fig_nid, para_nid))

    # Sample balanced 25 table + 25 figure items with valid local PNGs
    by_modal: dict[str, list[dict[str, Any]]] = {"table": [], "figure": []}
    for idx, fig_nid, para_nid in row_to_nids:
        row = raw_rows[idx]
        modal = str(row.get("modal", "figure")).strip().lower()
        fig_path = str(row.get("figure", "")).strip()
        if modal not in by_modal or not fig_path or not _resolve_repo_path(fig_path).exists():
            continue
        ans = str(row.get("answer", "")).strip()
        if not ans or not str(row.get("evidence_reference", "")).strip():
            continue
        anchor_pid = str(row["anchor_arxiv_id"]).strip()
        ref_pid = str(row["reference_arxiv_id"]).strip()
        ans_type = "exact" if len(ans.split()) <= 4 else "token_f1"
        by_modal[modal].append(
            {
                "sample_id": f"m3sciqa_val_{idx}",
                "category": f"m3sciqa_{modal}",
                "anchor_paper": anchor_pid,
                "gold_papers": [anchor_pid, ref_pid],
                "gold_nodes": [fig_nid, para_nid],
                "question": (
                    f"[Anchor paper: {anchor_pid}] {row['question']} "
                    f"(Locate supporting visual & reference passage across papers and cite node IDs.)"
                ),
                "answer": ans,
                "answer_type": ans_type,
            }
        )

    sampled: list[dict[str, Any]] = []
    for modal in ("table", "figure"):
        pool = list(by_modal[modal])
        rng.shuffle(pool)
        sampled.extend(pool[:per_modal])
    rng.shuffle(sampled)

    graph.save_json(graph_out)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    with test_out.open("w", encoding="utf-8") as fh:
        for item in sampled:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {"graph_stats": graph.stats(), "test_count": len(sampled), "modals": dict(Counter(x["category"] for x in sampled))}


def build_paperscope_ood(
    corpus_jsonl: Path,
    reasoning_jsonl: Path,
    graph_out: Path,
    test_out: Path,
    per_subtask: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build PaperScope Corpus-1 retrieval/reasoning graph over 500 papers and sample 40 balanced items."""
    corpus_rows = [json.loads(line) for line in corpus_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    reasoning_rows = [json.loads(line) for line in reasoning_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)

    graph = SciHeteroGraph()
    title_to_pid: dict[str, str] = {}
    corpus_pids: set[str] = set()
    for crow in corpus_rows:
        pid = str(crow["id"]).strip()
        title = str(crow["title"]).strip()
        corpus_pids.add(pid)
        title_to_pid[title.lower()] = pid
        graph.add_paper_meta(PaperMeta(paper_id=pid, title=title, abstract=f"ICLR OpenReview paper: {title}"))
        graph.add_node(
            GraphNode(
                node_id=f"{pid}::paper",
                node_type=NodeType.PAPER,
                paper_id=pid,
                title=title,
                text=f"Paper ID {pid}: {title}.",
            )
        )

    # Enrich papers with non-leaking shared concept hubs from source_paper_obj (NO rationale/answer used!)
    entity_hubs: set[str] = set()
    paper_concepts: dict[str, set[str]] = {}
    for row in reasoning_rows:
        spo = row.get("source_paper_obj") or {}
        if not isinstance(spo, dict):
            continue
        doc_ids = [d for d in _extract_doc_ids(row) if d in corpus_pids]
        concepts = [str(c).strip() for c in (spo.get("common_entities") or []) if str(c).strip()]
        top_ent_names = [
            str(ed.get("name", "")).strip()
            for ed in (spo.get("entity_details") or [])[:12]
            if isinstance(ed, dict) and ed.get("name")
        ]
        for pid in doc_ids:
            p_set = paper_concepts.setdefault(pid, set())
            for c in concepts + top_ent_names:
                if 2 <= len(c) <= 60:
                    p_set.add(c)

        # Connect papers sharing common_entities via BENCHMARK/concept hub nodes
        for cname in concepts[:6]:
            hub_id = f"hub::{_stable_id('ent', cname.lower())}"
            if hub_id not in entity_hubs:
                entity_hubs.add(hub_id)
                graph.add_node(
                    GraphNode(
                        node_id=hub_id,
                        node_type=NodeType.BENCHMARK,
                        paper_id="GLOBAL",
                        title=cname,
                        text=f"Shared PaperScope concept/entity hub: {cname}",
                    )
                )
            for pid in doc_ids:
                graph.add_edge(GraphEdge(f"{pid}::paper", hub_id, EdgeType.EVALUATES_ON))

    for pid, concepts in paper_concepts.items():
        if not concepts:
            continue
        concept_text = "Key scientific concepts and formulas indexed in paper: " + "; ".join(sorted(concepts)[:30])
        pnid = f"{pid}::p:concepts"
        graph.add_node(
            GraphNode(
                node_id=pnid,
                node_type=NodeType.PARAGRAPH,
                paper_id=pid,
                title="Indexed Concepts",
                text=concept_text,
            )
        )
        graph.add_edge(GraphEdge(f"{pid}::paper", pnid, EdgeType.CONTAINS))

    # Sample balanced N=40 across DEFAULT_REASONING_SUBTASKS (10 per subtask)
    by_subtask: dict[str, list[dict[str, Any]]] = {s: [] for s in sorted(DEFAULT_REASONING_SUBTASKS)}
    for row in reasoning_rows:
        st = str(row.get("subtask", "")).strip()
        if st not in by_subtask:
            continue
        doc_ids = _extract_doc_ids(row)
        gold_papers = [d for d in doc_ids if d in corpus_pids] or doc_ids
        ans = str(row.get("answer", "")).strip()
        if not gold_papers or not ans:
            continue
        ans_type = "exact" if len(ans.split()) <= 4 else "token_f1"
        by_subtask[st].append(
            {
                "sample_id": str(row.get("id", f"ps_{len(by_subtask[st])}")),
                "category": st,
                "gold_papers": gold_papers,
                "gold_nodes": [f"{pid}::paper" for pid in gold_papers if pid in corpus_pids],
                "question": str(row["question"]),
                "answer": ans,
                "answer_type": ans_type,
            }
        )

    sampled: list[dict[str, Any]] = []
    for st in sorted(by_subtask):
        pool = list(by_subtask[st])
        rng.shuffle(pool)
        sampled.extend(pool[:per_subtask])
    rng.shuffle(sampled)

    graph.save_json(graph_out)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    with test_out.open("w", encoding="utf-8") as fh:
        for item in sampled:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {"graph_stats": graph.stats(), "test_count": len(sampled), "subtasks": dict(Counter(x["category"] for x in sampled))}



def build_paperscope_graph_v2(corpus_jsonl: Path) -> SciHeteroGraph:
    """Unsupervised index: the ONLY input is the corpus title/ID file.

    No evaluation rows, target links, reasoning annotations, or inferred entities
    enter this function. Title terms occurring in >=2 papers become hubs.
    """
    graph = SciHeteroGraph()
    postings: dict[str, set[str]] = {}
    stop = set("a an the of for to in on and with by from via towards toward using is are as at into through".split())
    for line in corpus_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid, title = str(row["id"]).strip(), str(row["title"]).strip()
        graph.add_paper_meta(PaperMeta(paper_id=pid, title=title))
        graph.add_node(GraphNode(f"{pid}::paper", NodeType.PAPER, pid, title=title, text=title))
        for term in set(re.findall(r"[a-z][a-z0-9]+", title.casefold())) - stop:
            if len(term) >= 3:
                postings.setdefault(term, set()).add(pid)
    for term, pids in sorted(postings.items()):
        if len(pids) < 2:
            continue
        hub = f"hub::title_term::{term}"
        graph.add_node(GraphNode(hub, NodeType.BENCHMARK, "GLOBAL", title=term,
                                 text=term, metadata={"source": "corpus_title_term", "document_frequency": len(pids)}))
        for pid in sorted(pids):
            graph.add_edge(GraphEdge(f"{pid}::paper", hub, EdgeType.EVALUATES_ON))
    return graph


def build_paperscope_ood_v2(corpus_jsonl: Path, graph_out: Path,
                          frozen_test: Path, test_out: Path) -> dict[str, Any]:
    # Finish graph construction before opening the frozen evaluation split.
    if graph_out.name == "ood_paperscope_graph.json" or test_out.name == "ood_paperscope_test.jsonl":
        raise ValueError("v2 builder cannot overwrite frozen v1 outputs")
    graph = build_paperscope_graph_v2(corpus_jsonl)
    graph.save_json(graph_out)
    rows = [json.loads(line) for line in frozen_test.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 40:
        raise ValueError("Expected exactly 40 frozen PaperScope test items")
    pids = {p.paper_id for p in graph.list_papers()}
    if any(set(row["gold_papers"]) - pids for row in rows):
        raise ValueError("Evaluation targets missing from corpus")
    test_out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return {"graph_stats": graph.stats(), "test_count": len(rows), "graph_source": str(corpus_jsonl),
            "index_scope": "corpus titles and unsupervised title-term hubs only"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OOD evaluation graphs and test splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("/workspace/data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paperscope-v2", action="store_true", help="Build only leak-free v2 outputs; never write v1 files.")
    args = parser.parse_args()
    if args.paperscope_v2:
        info = build_paperscope_ood_v2(
            args.data_dir / "benchmarks/paperscope/corpus_1.jsonl",
            args.data_dir / "processed/ood_paperscope_graph_v2.json",
            args.data_dir / "processed/ood_paperscope_test.jsonl",
            args.data_dir / "processed/ood_paperscope_test_v2.jsonl")
        print(json.dumps(info, ensure_ascii=False))
        return

    m3_info = build_m3sciqa_ood(
        val_jsonl=args.data_dir / "benchmarks/m3sciqa/validation.jsonl",
        graph_out=args.data_dir / "processed/ood_m3sciqa_graph.json",
        test_out=args.data_dir / "processed/ood_m3sciqa_test.jsonl",
        per_modal=25,
        seed=args.seed,
    )
    print("M3SciQA OOD:", json.dumps(m3_info, ensure_ascii=False))

    ps_info = build_paperscope_ood(
        corpus_jsonl=args.data_dir / "benchmarks/paperscope/corpus_1.jsonl",
        reasoning_jsonl=args.data_dir / "benchmarks/paperscope/reasoning_corpus_1.jsonl",
        graph_out=args.data_dir / "processed/ood_paperscope_graph.json",
        test_out=args.data_dir / "processed/ood_paperscope_test.jsonl",
        per_subtask=10,
        seed=args.seed,
    )
    print("PaperScope OOD:", json.dumps(ps_info, ensure_ascii=False))


if __name__ == "__main__":
    main()
