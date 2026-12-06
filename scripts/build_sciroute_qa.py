"""Generate zero-leakage verifiable QA datasets (SciRoute-MMBench) from sciroute_graph.json."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from scigraph_rl.baselines.b3_react_agent import SYSTEM_PROMPT
from scigraph_rl.env.table_sandbox import grid_to_dataframe
from scigraph_rl.env.vlm_client import _resolve_repo_path
from scigraph_rl.graph.latex_macros import numeric_table_slices, normalize_metric
from scigraph_rl.graph.schema import EdgeType, GraphNode, NodeType
from scigraph_rl.graph.store import SciHeteroGraph


DOMAIN_KEYWORDS = (
    "llm",
    "language model",
    "retrieval",
    "rag",
    "rout",
    "rerank",
    "agent",
    "preference",
    "reasoning",
    "benchmark",
    "search engine",
)


def _is_domain_paper(meta_title: str, meta_abs: str) -> bool:
    txt = f"{meta_title} {meta_abs}".lower()
    return any(kw in txt for kw in DOMAIN_KEYWORDS)


def _truncate(text: str, max_len: int) -> str:
    s = re.sub(r"\s+", " ", str(text)).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


CLEAN_LABEL_BAD = {"avg", "average", "mean", "total", "all", "overall", "nan", "none", "-", "--"}
CLEAN_LABEL_FORBIDDEN = ("\\", "{", "}", "$")


def _is_clean_label(s: str) -> bool:
    t = str(s).strip()
    if len(t) < 2 or len(t) > 50:
        return False
    if any(c in t for c in CLEAN_LABEL_FORBIDDEN):
        return False
    if t.lower() in CLEAN_LABEL_BAD:
        return False
    return bool(re.search(r"[a-zA-Z]", t))


def _is_clean_metric_col(col: str) -> bool:
    c = str(col).strip()
    if not c or c.startswith("col_") or "\\" in c or "{" in c or "}" in c or len(c) > 35:
        return False
    if c.lower() in {"epoch", "step", "steps", "year", "size", "params", "rank", "id"}:
        return False
    return bool(re.search(r"[a-zA-Z]", c))


def _format_num(val: float) -> str:
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _extract_clean_table_entries(node: GraphNode, *, expand_latex: bool = False) -> list[dict[str, Any]]:
    """Return usable numeric metric slices from a TABLE node."""
    if expand_latex:
        return numeric_table_slices(node)
    df = grid_to_dataframe(node.metadata.get("parsed_grid") or [])
    if len(df) < 3 or len(df.columns) < 2:
        return []
    id_col = str(df.columns[0])
    if "\\" in id_col or "{" in id_col:
        return []

    slices: list[dict[str, Any]] = []
    for col in df.columns[1:]:
        col_name = str(col)
        if not _is_clean_metric_col(col_name):
            continue
        if df[col].dtype.kind not in ("i", "f"):
            continue
        valid_rows: list[tuple[str, float]] = []
        seen_names: set[str] = set()
        for _, row in df.iterrows():
            name = str(row[id_col]).strip()
            val = row[col]
            if not _is_clean_label(name) or name in seen_names:
                continue
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                continue
            seen_names.add(name)
            valid_rows.append((name, float(val)))
        if len(valid_rows) < 3:
            continue
        valid_rows.sort(key=lambda x: x[1], reverse=True)
        if valid_rows[0][1] <= valid_rows[1][1] + 1e-5:
            continue
        slices.append(
            {
                "table_node": node,
                "id_col": id_col,
                "metric_col": col_name,
                "rows_desc": valid_rows,
            }
        )
    return slices


def _mask_ref_sentence(raw_sentence: str, target_label: str, placeholder: str) -> str | None:
    """Mask target \\ref{target_label} into placeholder without leaking label digits."""
    if not raw_sentence or target_label not in raw_sentence:
        return None
    masked = re.sub(
        rf"(?:Figure|Fig\.?|Table|Equation|Eq\.?)\s*~?\(?\s*\\(?:auto|c|C|eq)?ref\s*\{{\s*{re.escape(target_label)}\s*\}}\s*\)?",
        placeholder,
        raw_sentence,
    )
    if placeholder not in masked:
        masked = re.sub(
            rf"\\(?:auto|c|C|eq)?ref\s*\{{\s*{re.escape(target_label)}\s*\}}",
            placeholder,
            raw_sentence,
        )
    if placeholder not in masked:
        return None
    masked = re.sub(r"\\(?:auto|c|C|eq)?ref\s*\{[^}]+\}", "[REF]", masked)
    masked = re.sub(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\s*\{[^}]+\}", "", masked)
    masked = re.sub(r"\s+", " ", masked).strip()
    if len(masked) < 40 or len(masked) > 360:
        return None
    return masked


def frozen_paper_split(graph: SciHeteroGraph, frozen_test: Path) -> tuple[set[str], set[str]]:
    test_pids = {str(pid) for line in frozen_test.read_text(encoding="utf-8").splitlines()
                 if line.strip() for pid in json.loads(line)["paper_ids"]}
    domain = {p.paper_id for p in graph.list_papers() if _is_domain_paper(p.title, p.abstract)}
    train_pids = domain - test_pids
    if len(train_pids) != 28 or len(test_pids) != 9 or not test_pids <= domain:
        raise ValueError(f"Expected frozen 28/9 paper split; got {len(train_pids)}/{len(test_pids)}")
    return train_pids, test_pids


def build_train_subgraph(graph: SciHeteroGraph, train_pids: set[str], test_pids: set[str]) -> SciHeteroGraph:
    """Induce edges/hub peers and remove held-out reference text from observations."""
    if train_pids & test_pids:
        raise ValueError("Train/test paper overlap")
    payload = graph.to_dict()
    excluded = {p.paper_id for p in graph.list_papers()} - train_pids
    forbidden = set(excluded)
    excluded_text = set()
    forbidden.update(p.title for p in graph.list_papers() if p.paper_id in excluded and p.title)
    for node in payload["nodes"]:
        if node["paper_id"] in excluded:
            forbidden.add(node["node_id"])
            if len(node.get("text", "")) >= 12:
                excluded_text.add(node["text"])
    excluded_sources = set()
    for edge in payload["edges"]:
        target = graph.get_node(edge["dst"])
        if target and target.paper_id in excluded and edge["edge_type"] == "CITES":
            excluded_sources.add(edge["src"])
            key = edge.get("metadata", {}).get("cite_key")
            if key:
                forbidden.add(key)
    pattern = re.compile("|".join(re.escape(x) for x in sorted(forbidden, key=len, reverse=True))) if forbidden else None
    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            if value in excluded_text:
                return "[held-out reference removed]"
            return pattern.sub("[held-out reference removed]", value) if pattern else value
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, dict):
            return {scrub(k): scrub(v) for k, v in value.items()}
        return value
    nodes = [scrub(n) for n in payload["nodes"] if n["paper_id"] in train_pids]
    for n in nodes:
        if n["node_id"] in excluded_sources:
            n["text"] = ""
            n["metadata"].pop("latex_raw", None)
    ids = {n["node_id"] for n in nodes}
    # Rebuild hubs from their benchmark names only; never reuse global peer metadata.
    for n in payload["nodes"]:
        if n["node_type"] == "BENCHMARK" and any(
            e["src"] in ids and e["dst"] == n["node_id"] for e in payload["edges"]
        ):
            nodes.append({"node_id": n["node_id"], "node_type": "BENCHMARK", "paper_id": "GLOBAL",
                          "title": n["title"], "text": n["title"], "metadata": {"benchmark_name": n["title"]}})
    ids = {n["node_id"] for n in nodes}
    return SciHeteroGraph.from_dict({
        "papers": [scrub(p) for p in payload["papers"] if p["paper_id"] in train_pids],
        "nodes": nodes,
        "edges": [scrub(e) for e in payload["edges"] if e["src"] in ids and e["dst"] in ids],
    })


RENDERABLE_IMAGE_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}


def has_renderable_image(image_paths: list[str] | tuple[str, ...]) -> bool:
    """Return True if any figure path resolves across host/container to a VLM-supported image."""
    for raw_path in image_paths:
        resolved = _resolve_repo_path(str(raw_path))
        if resolved.is_file() and resolved.suffix.lower() in RENDERABLE_IMAGE_EXTS:
            return True
    return False


def related_figures(graph: SciHeteroGraph, table: GraphNode, metric: str = "") -> list[GraphNode]:
    """Require same-paper reference grounding and shared experimental/metric context."""
    stop = {"table", "figure", "results", "performance", "comparison", "with", "across", "models", "model", "the", "and"}
    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z][a-z0-9]+", text.lower())) - stop
    table_words = words(str(table.metadata.get("caption", table.text)))
    metric_words = words(metric)
    aliases = {"acc": "accuracy", "ndcg": "ndcg", "score": "scores"}
    metric_words |= {aliases[w] for w in metric_words if w in aliases}
    incoming = graph.get_incoming(table.node_id, [EdgeType.REFERS_TO])
    table_paras = {n.node_id for _, n in incoming}
    result = []
    for figure in graph.iter_nodes([NodeType.FIGURE], paper_id=table.paper_id):
        if not has_renderable_image(figure.metadata.get("image_paths", [])):
            continue
        figure_paras = {n.node_id for _, n in graph.get_incoming(figure.node_id, [EdgeType.REFERS_TO])}
        fw = words(str(figure.metadata.get("caption", figure.text)) + " " + str(figure.metadata.get("vector_texts", "")))
        label_a = str(table.metadata.get("label", "")).split(":")[-1]
        label_b = str(figure.metadata.get("label", "")).split(":")[-1]
        adjacent = any(
            dst.node_id in figure_paras
            for para in table_paras for _, dst in graph.get_outgoing(para, [EdgeType.NEXT]) + graph.get_incoming(para, [EdgeType.NEXT])
        )
        shared_context = table_words & fw
        core_metrics = {"accuracy", "recall", "ndcg", "score", "scores", "f1", "cost"}
        grounded = bool(table_paras & figure_paras) or bool(label_a and label_a == label_b and table_paras and figure_paras)
        # Adjacent reference passages are accepted only with an explicit metric match.
        grounded = grounded or bool(adjacent and metric_words & fw and len(shared_context) >= 2)
        if grounded and shared_context and (not metric or metric_words & fw or shared_context & core_metrics):
            result.append(figure)
    return result


# Explicit paired experiments: unlike caption similarity, these pairs report the
# same metric for the same entries. Keep this separate from exploratory relevance.
DUAL_MODAL_PAIRS = {
    ("2609.17542::tab:pathb", "SAE"): "2609.17542::fig:pathb",
    ("2504.20595::tab:main_nlp", "MMLU"): "2504.20595::fig:fig1",
    ("2504.20595::tab:main_nlp", "GPQA"): "2504.20595::fig:fig1",
}


def dual_modal_figures(graph: SciHeteroGraph, table: GraphNode, metric: str) -> list[GraphNode]:
    figure_id = DUAL_MODAL_PAIRS.get((table.node_id, metric))
    if not figure_id:
        return []
    return [f for f in related_figures(graph, table, metric) if f.node_id == figure_id]


def inventory_training_graph(graph: SciHeteroGraph, paper_ids: set[str]) -> dict[str, int]:
    slices = {pid: [s for n in graph.iter_nodes([NodeType.TABLE], paper_id=pid)
                    for s in _extract_clean_table_entries(n)] for pid in paper_ids}
    citations = [(n, e, dst) for n in graph.iter_nodes([NodeType.PARAGRAPH])
                 for e, dst in graph.get_outgoing(n.node_id, [EdgeType.CITES])
                 if n.paper_id in paper_ids and dst.paper_id in paper_ids]
    pairs = {tuple(sorted((n.paper_id, d.paper_id))) for n, _, d in citations if n.paper_id != d.paper_id}
    for hub in graph.iter_nodes([NodeType.BENCHMARK]):
        peers = sorted({n.paper_id for _, n in graph.get_incoming(hub.node_id) if n.paper_id in paper_ids})
        pairs.update((a, b) for i, a in enumerate(peers) for b in peers[i + 1:])
    return {"papers": len(paper_ids), "independent_pairs": len(pairs),
            "citation_paths": len(citations), "numeric_slices": sum(map(len, slices.values()))}


def _split_papers_preserving_hubs(
    graph: SciHeteroGraph,
    domain_pids: list[str],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Split papers 75/25 with zero overlap while ensuring rich connected L2 pairs in BOTH splits."""
    rng = random.Random(seed)
    target_test = max(6, round(len(domain_pids) * test_ratio))
    domain_set = set(domain_pids)

    # Identify papers with clean numeric tables so both splits have connected L2 pairs
    has_tab = {
        pid
        for pid in domain_set
        if any(_extract_clean_table_entries(t) for t in graph.iter_nodes([NodeType.TABLE], paper_id=pid))
    }

    # Find BEIR/BRIGHT-like 2-3 paper cluster with clean tables for held-out test set
    test_papers: set[str] = set()
    for hub in graph.iter_nodes([NodeType.BENCHMARK]):
        hp = sorted({n.paper_id for _, n in graph.get_incoming(hub.node_id) if n.paper_id in has_tab})
        if 2 <= len(hp) <= 3:
            test_papers.update(hp)
            # Also bring along one direct CITES peer with tables if still under budget
            for pid in list(hp):
                for _, dst_p in graph.expand_citations(f"{pid}::paper")["cites"]:
                    if dst_p.paper_id in has_tab and len(test_papers) < target_test - 3:
                        test_papers.add(dst_p.paper_id)
                        break
            break

    # Ensure another CITES pair (including non-table -> table citation hop) in test if room remains
    for pid in sorted(domain_set - test_papers):
        if len(test_papers) >= target_test - 2:
            break
        if pid in has_tab:
            continue
        for _, dst_p in graph.expand_citations(f"{pid}::paper")["cites"]:
            if dst_p.paper_id in has_tab and dst_p.paper_id not in test_papers:
                test_papers.add(pid)
                test_papers.add(dst_p.paper_id)
                break
        if len(test_papers) >= 5:
            break

    # Fill remaining test slots from non-hub papers so train keeps its own MMLU/CITES clusters intact
    remaining = sorted(domain_set - test_papers)
    rng.shuffle(remaining)
    for pid in remaining:
        if len(test_papers) >= target_test:
            break
        # Keep 2304.12244 / 2404.14618 / 2305.05176 / 2402.18571 / 2402.07314 in train for rich train L2
        if pid in {"2304.12244", "2404.14618", "2305.05176", "2402.18571", "2402.07314"}:
            continue
        test_papers.add(pid)

    train_papers = domain_set - test_papers
    assert not (train_papers & test_papers), "Data leakage between train and test papers!"
    return train_papers, test_papers


def _generate_split_items(
    graph: SciHeteroGraph,
    paper_ids: set[str],
    split_name: str,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    paper_titles = {p.paper_id: p.title for p in graph.list_papers()}

    paper_tables: dict[str, list[dict[str, Any]]] = {}
    for pid in sorted(paper_ids):
        t_slices: list[dict[str, Any]] = []
        for tnode in graph.iter_nodes([NodeType.TABLE], paper_id=pid):
            t_slices.extend(_extract_clean_table_entries(tnode))
        if t_slices:
            paper_tables[pid] = t_slices

        used_tabs = 0
        for sl in t_slices:
            if used_tabs >= 3:
                break
            tnode = sl["table_node"]
            cap = _truncate(tnode.metadata.get("caption", tnode.title), 140)
            metric_col = sl["metric_col"]
            id_col = sl["id_col"]
            rows_desc = sl["rows_desc"]
            best_name, best_val = rows_desc[0]
            comp_name, comp_val = rows_desc[-1]

            items.append(
                {
                    "sample_id": f"{split_name}_tab_max_{len(items)}",
                    "category": "L1_table_argmax",
                    "paper_ids": [pid],
                    "question": (
                        f"In '{paper_titles.get(pid, pid)}' ({pid}), according to table '{cap}', "
                        f"which {id_col} achieves the highest {metric_col}? Return the exact entry name."
                    ),
                    "answer": best_name,
                    "gold_nodes": [tnode.node_id],
                    "answer_type": "exact",
                }
            )
            items.append(
                {
                    "sample_id": f"{split_name}_tab_diff_{len(items)}",
                    "category": "L1_table_diff",
                    "paper_ids": [pid],
                    "question": (
                        f"In '{paper_titles.get(pid, pid)}' ({pid}), according to table '{cap}', "
                        f"what is the absolute difference in {metric_col} between '{best_name}' and '{comp_name}'?"
                    ),
                    "answer": _format_num(abs(best_val - comp_val)),
                    "gold_nodes": [tnode.node_id],
                    "answer_type": "numeric",
                }
            )
            figures = dual_modal_figures(graph, tnode, metric_col)
            if figures:
                items.append({
                    "sample_id": f"{split_name}_dual_{len(items)}", "category": "L1_dual_modal",
                    "paper_ids": [pid],
                    "question": (f"In '{paper_titles.get(pid, pid)}' ({pid}), using table '{cap}' or the corresponding "
                                 f"figure reporting {metric_col}, which {id_col} achieves the highest {metric_col}? Return the exact entry name."),
                    "answer": best_name, "gold_nodes": [tnode.node_id], "answer_type": "exact",
                    "figure_node_id": figures[0].node_id, "id_col": id_col, "metric_col": metric_col,
                    "alternative_gold_nodes": [[figures[0].node_id]],
                })
            used_tabs += 1

        fig_count = 0
        eq_count = 0
        seen_figs: set[str] = set()
        seen_eqs: set[str] = set()
        for pnode in graph.iter_nodes([NodeType.PARAGRAPH], paper_id=pid):
            raw_para = str(pnode.metadata.get("latex_raw", ""))
            for edge, dst in graph.get_outgoing(pnode.node_id, [EdgeType.REFERS_TO]):
                lbl = str(edge.metadata.get("label", ""))
                sent_m = re.search(rf"([^.\n]*\\(?:auto|c|C|eq)?ref\s*\{{\s*{re.escape(lbl)}\s*\}}[^.\n]*\.?)", raw_para)
                raw_sent = sent_m.group(1) if sent_m else str(edge.metadata.get("context_sentence", ""))

                if dst.node_type == NodeType.FIGURE and fig_count < 3 and dst.node_id not in seen_figs:
                    if not has_renderable_image(dst.metadata.get("image_paths", [])):
                        continue
                    masked = _mask_ref_sentence(raw_sent, lbl, "[TARGET_FIGURE]")
                    if masked:
                        seen_figs.add(dst.node_id)
                        fig_count += 1
                        items.append(
                            {
                                "sample_id": f"{split_name}_fig_{len(items)}",
                                "category": "L1_figure_grounding",
                                "paper_ids": [pid],
                                "question": (
                                    f"In '{paper_titles.get(pid, pid)}' ({pid}), the text states: "
                                    f"\"{masked}\". Inspect the paper's figures and return the exact graph node ID "
                                    f"of [TARGET_FIGURE] (format: {pid}::...)."
                                ),
                                "answer": dst.node_id,
                                "gold_nodes": [dst.node_id],
                                "answer_type": "exact",
                            }
                        )

                elif dst.node_type == NodeType.EQUATION and eq_count < 3 and dst.node_id not in seen_eqs:
                    masked = _mask_ref_sentence(raw_sent, lbl, "[TARGET_EQUATION]")
                    if masked:
                        seen_eqs.add(dst.node_id)
                        eq_count += 1
                        items.append(
                            {
                                "sample_id": f"{split_name}_eq_{len(items)}",
                                "category": "L1_equation_lookup",
                                "paper_ids": [pid],
                                "question": (
                                    f"In '{paper_titles.get(pid, pid)}' ({pid}), the authors write: "
                                    f"\"{masked}\". Find and return the exact graph node ID of [TARGET_EQUATION] "
                                    f"(format: {pid}::...)."
                                ),
                                "answer": dst.node_id,
                                "gold_nodes": [dst.node_id],
                                "answer_type": "exact",
                            }
                        )

    # L2 Pattern A: Cross-paper table comparison within split via BENCHMARK Hubs & CITES
    candidate_pairs: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for hub in graph.iter_nodes([NodeType.BENCHMARK]):
        hub_pids = sorted({n.paper_id for _, n in graph.get_incoming(hub.node_id) if n.paper_id in paper_tables})
        for i in range(len(hub_pids)):
            for j in range(i + 1, len(hub_pids)):
                pair = (hub_pids[i], hub_pids[j])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    candidate_pairs.append((pair[0], pair[1], f"shared benchmark {hub.title}"))

    for pid_a in sorted(paper_tables):
        for _, dst_p in graph.expand_citations(f"{pid_a}::paper")["cites"]:
            pid_b = dst_p.paper_id
            if pid_b in paper_tables and pid_b != pid_a:
                pair = tuple(sorted((pid_a, pid_b)))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)  # type: ignore[arg-type]
                    candidate_pairs.append((pair[0], pair[1], "cross-paper citation link"))

    l2_tab_count = 0
    for pid_a, pid_b, rel_desc in candidate_pairs:
        slices_a = paper_tables[pid_a]
        slices_b = paper_tables[pid_b]
        per_pair = 0
        for sa in slices_a:
            for sb in slices_b:
                if per_pair >= 12 or l2_tab_count >= 120:
                    break
                if normalize_metric(sa["metric_col"]) != normalize_metric(sb["metric_col"]):
                    continue
                name_a, val_a = sa["rows_desc"][0]
                name_b, val_b = sb["rows_desc"][0]
                same_scale = (5.0 <= val_a <= 100.0 and 5.0 <= val_b <= 100.0) or (
                    0.0 <= val_a <= 1.5 and 0.0 <= val_b <= 1.5
                )
                if not same_scale or sa["table_node"].node_id == sb["table_node"].node_id:
                    continue
                if rel_desc.startswith("shared benchmark "):
                    benchmark = rel_desc.removeprefix("shared benchmark ")
                    hubs_a = {n.node_id for n in graph.expand_benchmark_hub(f"{pid_a}::paper")["hubs"] if n.title == benchmark}
                    hubs_b = {n.node_id for n in graph.expand_benchmark_hub(f"{pid_b}::paper")["hubs"] if n.title == benchmark}
                    if not hubs_a & hubs_b:
                        continue
                    peers = {n.paper_id for h in hubs_a & hubs_b for _, n in graph.get_incoming(h, [EdgeType.EVALUATES_ON])
                             if n.paper_id in paper_ids and n.paper_id != pid_a}
                else:
                    peers = {n.paper_id for _, n in graph.expand_citations(f"{pid_a}::paper")["cites"]
                             if n.paper_id in paper_ids and n.paper_id != pid_a}
                    if pid_b not in peers:
                        continue
                # Metric plus entry name disambiguate tables, but the target paper is
                # recoverable only by traversing the relation from the source.
                targets = {(pid, sl["table_node"].node_id) for pid in peers for sl in paper_tables.get(pid, [])
                           if sl["metric_col"] == sb["metric_col"] and any(n == name_b for n, _ in sl["rows_desc"])}
                if targets != {(pid_b, sb["table_node"].node_id)}:
                    continue
                cap_a = _truncate(sa["table_node"].metadata.get("caption", ""), 90)
                items.append(
                    {
                        "sample_id": f"{split_name}_l2tab_{len(items)}",
                        "category": "L2_cross_paper_table",
                        "table_specs": [{"metric_col": sa["metric_col"], "name": name_a},
                                        {"metric_col": sb["metric_col"], "name": name_b}],
                        "paper_ids": [pid_a, pid_b],
                        "question": (
                            f"Cross-paper comparison ({rel_desc}): compare the highest {sa['metric_col']} "
                            f"of '{name_a}' in '{paper_titles.get(pid_a, pid_a)}' ({pid_a}, table: '{cap_a}') "
                            f"with the highest {sb['metric_col']} of '{name_b}' in the unique related paper's table "
                            f"reached through this relation. What is the absolute difference between their scores?"
                        ),
                        "answer": _format_num(abs(val_a - val_b)),
                        "gold_nodes": [sa["table_node"].node_id, sb["table_node"].node_id],
                        "answer_type": "numeric",
                    }
                )
                per_pair += 1
                l2_tab_count += 1

    # L2 Pattern B: M3SciQA-style 2-paper citation hop (citing paragraph in Paper A -> table in cited Paper B)
    l2_cite_count = 0
    seen_cite_hops: set[tuple[str, str, str]] = set()
    for pid_a in sorted(paper_ids):
        for pnode in graph.iter_nodes([NodeType.PARAGRAPH], paper_id=pid_a):
            for edge, dst_paper in graph.get_outgoing(pnode.node_id, [EdgeType.CITES]):
                pid_b = dst_paper.paper_id
                if pid_b not in paper_ids or pid_b not in paper_tables:
                    continue
                cite_key = str(edge.metadata.get("cite_key", "")).strip()
                snippet = _truncate(re.sub(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\s*\{[^}]+\}", "", pnode.text), 130)
                if len(snippet) < 35:
                    continue
                # Only ask ambiguous-looking paths whose relation actually identifies one target paper.
                targets = {d.paper_id for e, d in graph.get_outgoing(pnode.node_id, [EdgeType.CITES])
                           if str(e.metadata.get("cite_key", "")).strip() == cite_key and d.paper_id in paper_ids}
                if len(targets) != 1:
                    continue
                for sb in paper_tables[pid_b]:
                    tab_b = sb["table_node"]
                    key = (pnode.node_id, tab_b.node_id, sb["metric_col"])
                    if key in seen_cite_hops:
                        continue
                    # A non-winning row/value disambiguates repeated metric columns
                    # without exposing the target paper/table title or graph ID.
                    anchor_name, anchor_val = sb["rows_desc"][-1]
                    metric_tables = {sl["table_node"].node_id for sl in paper_tables[pid_b]
                                     if sl["metric_col"] == sb["metric_col"]
                                     and any(n == anchor_name and abs(v - anchor_val) < 1e-8 for n, v in sl["rows_desc"])}
                    if metric_tables != {tab_b.node_id}:
                        continue
                    seen_cite_hops.add(key)
                    l2_cite_count += 1
                    items.append({
                        "sample_id": f"{split_name}_l2cite_{len(items)}", "category": "L2_citation_hop",
                        "paper_ids": [pid_a, pid_b],
                        "question": (f"In '{paper_titles.get(pid_a, pid_a)}' ({pid_a}), the passage states: "
                                     f"\"{snippet}\" and cites key '{cite_key}'. Locate the passage and follow its citation "
                                     f"to identify which {sb['id_col']} achieves the highest {sb['metric_col']}. "
                                     f"Use the table where '{anchor_name}' scores {_format_num(anchor_val)} on this metric. Return the exact entry name."),
                        "answer": sb["rows_desc"][0][0], "gold_nodes": [pnode.node_id, tab_b.node_id], "answer_type": "exact",
                        "id_col": sb["id_col"], "metric_col": sb["metric_col"],
                    })
                    base = items[-1]
                    # Distinct numeric tasks on each real citation path; no resampling
                    # or repetition of the same argmax answer to inflate the L2 count.
                    context = (f"In '{paper_titles.get(pid_a, pid_a)}' ({pid_a}), locate the passage \"{snippet}\" "
                               f"and follow its citation key '{cite_key}'. Use the cited paper's table reporting {sb['metric_col']} "
                               f"where '{anchor_name}' scores {_format_num(anchor_val)}. ")
                    best_name, best_val = sb["rows_desc"][0]
                    for operation in ("diff", "lookup"):
                        task = dict(base)
                        task["sample_id"] = f"{split_name}_l2cite_{len(items)}"
                        task["operation"] = operation
                        task["row_names"] = [best_name, anchor_name]
                        task["answer_type"] = "numeric"
                        if operation == "diff":
                            task["question"] = context + f"What is the absolute difference in {sb['metric_col']} between '{best_name}' and '{anchor_name}'?"
                            task["answer"] = _format_num(abs(best_val - anchor_val))
                        else:
                            task["question"] = context + f"What is the {sb['metric_col']} value for '{best_name}'?"
                            task["answer"] = _format_num(best_val)
                        items.append(task)

    if split_name == "train":
        l1 = [x for x in items if not x["category"].startswith("L2_")]
        l2 = [x for x in items if x["category"].startswith("L2_")]
        rng.shuffle(l2)
        # Invalid cross-metric pairs must never be used to reach a quota.
        # If valid L2 paths are scarce, retain the same category balance by
        # reducing L1 deterministically, keeping every available L1 category.
        max_l1 = round(len(l2) * 0.77 / 0.23)
        if l2 and len(l1) > max_l1:
            representatives = {x["category"]: x for x in l1}
            required = list(representatives.values())
            remaining = [x for x in l1 if x not in required]
            rng.shuffle(remaining)
            l1 = required + remaining[:max(0, max_l1 - len(required))]
        items = l1 + l2[:max(1, round(len(l1) * 0.23 / 0.77))]
        for item in rng.sample(items, round(len(items) * 0.35)):
            for pid in paper_ids:
                item["question"] = item["question"].replace(f" ({pid})", "").replace(f"({pid}, table:", "(table:")
            item["open_retrieval"] = True
    rng.shuffle(items)
    return items


def generate_dual_visual_items(graph: SciHeteroGraph, test_pids: set[str], seed: int = 42) -> list[dict[str, Any]]:
    """Independent paired-modality evaluation: numeric lookups and differences.

    Every answer comes from a real table slice with a grounded corresponding figure;
    figure node IDs are evidence alternatives, never the answers to visual questions.
    """
    bases = [x for x in _generate_split_items(graph, test_pids, "test_dual", seed)
             if x["category"] == "L1_dual_modal"]
    result = []
    for base in bases:
        table = graph.get_node(base["gold_nodes"][0])
        sl = next(s for s in _extract_clean_table_entries(table) if s["metric_col"] == base["metric_col"])
        rows = sl["rows_desc"][:4]
        prefix = f"In '{next(p.title for p in graph.list_papers() if p.paper_id == table.paper_id)}', use the table or corresponding figure reporting {base['metric_col']}. "
        result.append(dict(base, sample_id=f"test_dual_{len(result)}"))
        for i, (name, value) in enumerate(rows):
            result.append(dict(base, sample_id=f"test_dual_{len(result)}", answer_type="numeric", answer=_format_num(value),
                               question=prefix + f"What is the {base['metric_col']} value for '{name}'?"))
            for other, other_value in rows[i + 1:]:
                result.append(dict(base, sample_id=f"test_dual_{len(result)}", answer_type="numeric",
                                   answer=_format_num(abs(value - other_value)),
                                   question=prefix + f"What is the absolute difference in {base['metric_col']} between '{name}' and '{other}'?"))
        if len(rows) >= 2:
            a_name, a_value = rows[0]
            b_name, b_value = rows[-1]
            result.append(dict(base, sample_id=f"test_dual_{len(result)}", answer_type="numeric",
                               answer=_format_num((a_value + b_value) / 2),
                               question=prefix + f"What is the arithmetic mean of the {base['metric_col']} values for '{a_name}' and '{b_name}'?"))
            if b_value != 0:
                result.append(dict(base, sample_id=f"test_dual_{len(result)}", answer_type="numeric",
                                   answer=_format_num(a_value / b_value),
                                   question=prefix + f"What is the ratio of the {base['metric_col']} value of '{a_name}' to that of '{b_name}'?"))
    random.Random(seed).shuffle(result)
    return result[:25]


def _to_verl_dataframe(items: list[dict[str, Any]], reward_config_path: str) -> pd.DataFrame:
    rows = []
    for item in items:
        rows.append(
            {
                "data_source": "sciroute_mmbench",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["question"]},
                ],
                "agent_name": "tool_agent",
                "ability": item["category"],
                "reward_model": {
                    "style": "rule",
                    "ground_truth": {
                        "answer": item["answer"],
                        "gold_nodes": item["gold_nodes"],
                        "answer_type": item["answer_type"],
                        "alternative_gold_nodes": item.get("alternative_gold_nodes", []),
                    },
                },
                "extra_info": {
                    "sample_id": item["sample_id"],
                    "category": item["category"],
                    "query": item["question"],
                    "reward_config_path": reward_config_path,
                    "task_metadata": {k: v for k, v in item.items() if k not in {"question", "answer", "gold_nodes"}},
                },
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training-only SciRoute data while preserving the frozen test set.")
    parser.add_argument("--graph-path", type=Path, default=Path("data/processed/sciroute_graph.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--freeze-test", action="store_true", help="Preserve frozen test papers (always enforced).")
    parser.add_argument("--frozen-test-path", type=Path, default=Path("data/processed/sciroute_test.jsonl"))
    parser.add_argument("--dual-visual-out", type=Path, nargs="?", const=Path("data/processed/sciroute_test_dual_visual.jsonl"), help="Optional independent test dual-modal JSONL export.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    graph = SciHeteroGraph.load_json(args.graph_path)
    train_pids, test_pids = frozen_paper_split(graph, args.frozen_test_path)
    train_graph = build_train_subgraph(graph, train_pids, test_pids)
    print("Training inventory:", json.dumps(inventory_training_graph(train_graph, train_pids), sort_keys=True))
    print("Training paper IDs:", sorted(train_pids))
    print("Frozen test paper IDs:", sorted(test_pids))
    train_all = _generate_split_items(train_graph, train_pids, "train", seed=args.seed)
    # Stratify validation so rare/long categories remain represented in training.
    train_items, val_items = [], []
    for category in sorted({x["category"] for x in train_all}):
        group = [x for x in train_all if x["category"] == category]
        nval = max(1, len(group) // 8) if len(group) > 1 else 0
        val_items.extend(group[:nval])
        train_items.extend(group[nval:])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_graph.save_json(args.out_dir / "sciroute_train_graph.json")
    _to_verl_dataframe(train_items, "/workspace/configs/reward_ours.yaml").to_parquet(args.out_dir / "sciroute_train.parquet", index=False)
    _to_verl_dataframe(val_items, "/workspace/configs/reward_ours.yaml").to_parquet(args.out_dir / "sciroute_val.parquet", index=False)
    if args.dual_visual_out:
        protected = {Path("data/processed") / name for name in (
            "sciroute_test.jsonl", "sciroute_graph.json", "ood_m3sciqa_test.jsonl", "ood_m3sciqa_graph.json",
            "ood_paperscope_test.jsonl", "ood_paperscope_graph.json")}
        if args.dual_visual_out.resolve() in {p.resolve() for p in protected} | {args.frozen_test_path.resolve(), args.graph_path.resolve()}:
            raise ValueError("Refusing to overwrite frozen/input data")
        auxiliary = generate_dual_visual_items(graph, test_pids, seed=args.seed + 1)
        assert all(set(x["paper_ids"]) <= test_pids for x in auxiliary)
        args.dual_visual_out.parent.mkdir(parents=True, exist_ok=True)
        args.dual_visual_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in auxiliary), encoding="utf-8")
        print(f"Independent dual-visual items: {len(auxiliary)} (only grounded figure/table pairs)")
    print("Train:", len(train_items), dict(Counter(x["category"] for x in train_items)))
    print("Val:", len(val_items), dict(Counter(x["category"] for x in val_items)))


if __name__ == "__main__":
    main()
