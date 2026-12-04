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


def _is_clean_label(s: str) -> bool:
    t = str(s).strip()
    if len(t) < 2 or len(t) > 50:
        return False
    if "\\" in t or "{" in t or "}" in t or "$" in t:
        return False
    if t.lower() in {"avg", "average", "mean", "total", "all", "overall", "nan", "none", "-", "--"}:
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


def _extract_clean_table_entries(node: GraphNode) -> list[dict[str, Any]]:
    """Return usable numeric metric slices from a TABLE node."""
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
                    if not any(Path(ip).exists() for ip in dst.metadata.get("image_paths", [])):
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
                if per_pair >= 3 or l2_tab_count >= 20:
                    break
                name_a, val_a = sa["rows_desc"][0]
                name_b, val_b = sb["rows_desc"][0]
                same_scale = (5.0 <= val_a <= 100.0 and 5.0 <= val_b <= 100.0) or (
                    0.0 <= val_a <= 1.5 and 0.0 <= val_b <= 1.5
                )
                if not same_scale or sa["table_node"].node_id == sb["table_node"].node_id:
                    continue
                cap_a = _truncate(sa["table_node"].metadata.get("caption", ""), 90)
                cap_b = _truncate(sb["table_node"].metadata.get("caption", ""), 90)
                items.append(
                    {
                        "sample_id": f"{split_name}_l2tab_{len(items)}",
                        "category": "L2_cross_paper_table",
                        "paper_ids": [pid_a, pid_b],
                        "question": (
                            f"Cross-paper comparison ({rel_desc}): compare the highest {sa['metric_col']} "
                            f"of '{name_a}' in '{paper_titles.get(pid_a, pid_a)}' ({pid_a}, table: '{cap_a}') "
                            f"with the highest {sb['metric_col']} of '{name_b}' in '{paper_titles.get(pid_b, pid_b)}' "
                            f"({pid_b}, table: '{cap_b}'). What is the absolute difference between their scores?"
                        ),
                        "answer": _format_num(abs(val_a - val_b)),
                        "gold_nodes": [sa["table_node"].node_id, sb["table_node"].node_id],
                        "answer_type": "numeric",
                    }
                )
                per_pair += 1
                l2_tab_count += 1
                break

    # L2 Pattern B: M3SciQA-style 2-paper citation hop (citing paragraph in Paper A -> table in cited Paper B)
    l2_cite_count = 0
    seen_cite_hops: set[tuple[str, str]] = set()
    for pid_a in sorted(paper_ids):
        for pnode in graph.iter_nodes([NodeType.PARAGRAPH], paper_id=pid_a):
            for edge, dst_paper in graph.get_outgoing(pnode.node_id, [EdgeType.CITES]):
                pid_b = dst_paper.paper_id
                if pid_b not in paper_ids or pid_b not in paper_tables:
                    continue
                if (pid_a, pid_b) in seen_cite_hops:
                    continue
                cite_key = str(edge.metadata.get("cite_key", "")).strip()
                sb = paper_tables[pid_b][0]
                tab_b = sb["table_node"]
                cap_b = _truncate(tab_b.metadata.get("caption", tab_b.title), 110)
                best_name, _ = sb["rows_desc"][0]
                snippet = _truncate(re.sub(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\s*\{[^}]+\}", "", pnode.text), 130)
                if len(snippet) < 35:
                    continue
                seen_cite_hops.add((pid_a, pid_b))
                l2_cite_count += 1
                items.append(
                    {
                        "sample_id": f"{split_name}_l2cite_{len(items)}",
                        "category": "L2_citation_hop",
                        "paper_ids": [pid_a, pid_b],
                        "question": (
                            f"In '{paper_titles.get(pid_a, pid_a)}' ({pid_a}), paragraph {pnode.node_id} states: "
                            f"\"{snippet}\" and cites key '{cite_key}'. Follow the citation link to the cited paper "
                            f"({pid_b}) and inspect table '{cap_b}' to identify which {sb['id_col']} achieves the "
                            f"highest {sb['metric_col']}. Return the exact entry name."
                        ),
                        "answer": best_name,
                        "gold_nodes": [pnode.node_id, tab_b.node_id],
                        "answer_type": "exact",
                    }
                )
                if l2_cite_count >= 12:
                    break
            if l2_cite_count >= 12:
                break

    rng.shuffle(items)
    return items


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
                    },
                },
                "extra_info": {
                    "sample_id": item["sample_id"],
                    "category": item["category"],
                    "query": item["question"],
                    "reward_config_path": reward_config_path,
                },
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate zero-leakage SciRoute-MMBench train/val/test datasets.")
    parser.add_argument("--graph-path", type=Path, default=Path("data/processed/sciroute_graph.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    graph = SciHeteroGraph.load_json(args.graph_path)
    domain_pids = sorted(
        p.paper_id for p in graph.list_papers() if _is_domain_paper(p.title, p.abstract)
    )
    print(f"Domain-relevant papers: {len(domain_pids)} / {len(graph.list_papers())}")

    train_pids, test_pids = _split_papers_preserving_hubs(graph, domain_pids, test_ratio=0.25, seed=args.seed)
    print(f"Paper split (zero overlap): train={len(train_pids)}, test={len(test_pids)}")

    train_all = _generate_split_items(graph, train_pids, split_name="train", seed=args.seed)
    test_items = _generate_split_items(graph, test_pids, split_name="test", seed=args.seed + 1)

    val_size = max(16, len(train_all) // 8)
    val_items = train_all[:val_size]
    train_items = train_all[val_size:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_pq = args.out_dir / "sciroute_train.parquet"
    val_pq = args.out_dir / "sciroute_val.parquet"
    test_jsonl = args.out_dir / "sciroute_test.jsonl"

    _to_verl_dataframe(train_items, "/workspace/configs/reward_ours.yaml").to_parquet(train_pq, index=False)
    _to_verl_dataframe(val_items, "/workspace/configs/reward_ours.yaml").to_parquet(val_pq, index=False)
    with test_jsonl.open("w", encoding="utf-8") as fh:
        for item in test_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n=== Dataset Summary ===")
    print(f"Train parquet ({len(train_items)}): {dict(Counter(x['category'] for x in train_items))}")
    print(f"Val parquet   ({len(val_items)}): {dict(Counter(x['category'] for x in val_items))}")
    print(f"Test jsonl    ({len(test_items)}): {dict(Counter(x['category'] for x in test_items))}")

    print("\n=== Sample L2 Test Records ===")
    shown_l2 = 0
    for item in test_items:
        if item["category"].startswith("L2_"):
            print(json.dumps(item, ensure_ascii=False))
            shown_l2 += 1
            if shown_l2 >= 2:
                break


if __name__ == "__main__":
    main()
