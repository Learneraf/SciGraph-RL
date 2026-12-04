"""Synthesize cost-optimal, grounded multi-turn SFT trajectories on sciroute_train.parquet only."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from scigraph_rl.baselines.b3_react_agent import SYSTEM_PROMPT
from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.env.table_sandbox import grid_to_dataframe
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.schema import EdgeType, NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward


def _extract_keywords(text: str, max_words: int = 8) -> str:
    cleaned = re.sub(r"\[TARGET_(?:FIGURE|EQUATION)\]|\[REF\]", " ", text)
    cleaned = re.sub(r"\\[a-zA-Z]+\*?|\{|\}|\$", " ", cleaned)
    tokens = [t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", cleaned)]
    stop = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "into", "paper", "figure", "table", "equation", "shows", "show", "states", "authors", "write"}
    kept = [t for t in tokens if t.lower() not in stop]
    return " ".join(kept[:max_words]) or " ".join(tokens[:max_words]) or "experiment"


def _match_df_cols(df: pd.DataFrame, id_hint: str, metric_hint: str) -> tuple[str, str]:
    cols = [str(c) for c in df.columns]
    id_col = id_hint if id_hint in cols else cols[0]
    metric_col = metric_hint if metric_hint in cols else ""
    if not metric_col:
        for c in cols[1:]:
            if metric_hint.lower() in c.lower() or c.lower() in metric_hint.lower():
                metric_col = c
                break
    if not metric_col:
        metric_col = cols[-1]
    return id_col, metric_col


def _argmax_python(id_col: str, metric_col: str) -> str:
    return (
        "bad = {'avg', 'average', 'mean', 'total', 'all', 'overall', 'nan', 'none', '-', '--'}\n"
        f"sub = df.dropna(subset=[{metric_col!r}])\n"
        f"sub = sub[sub[{id_col!r}].astype(str).apply(lambda s: len(s.strip()) >= 2 and s.strip().lower() not in bad and not any(c in s for c in ('\\\\', '{{', '}}', '$')))]\n"
        f"result = str(sub.loc[sub[{metric_col!r}].idxmax(), {id_col!r}]).strip()"
    )


def _lookup_val_python(id_col: str, metric_col: str, row_name: str) -> str:
    return f"result = float(df.loc[df[{id_col!r}].astype(str).str.strip() == {row_name!r}, {metric_col!r}].dropna().iloc[0])"


def _diff_python(id_col: str, metric_col: str, name_a: str, name_b: str) -> str:
    return (
        f"a = float(df.loc[df[{id_col!r}].astype(str).str.strip() == {name_a!r}, {metric_col!r}].dropna().iloc[0])\n"
        f"b = float(df.loc[df[{id_col!r}].astype(str).str.strip() == {name_b!r}, {metric_col!r}].dropna().iloc[0])\n"
        "result = round(abs(a - b), 4)"
    )


def _record_tool_turn(
    suite: GraphToolSuite,
    traj: TrajectoryRecord,
    messages: list[dict[str, Any]],
    call_idx: int,
    name: str,
    arguments: dict[str, Any],
) -> Any:
    res = suite.execute(name, arguments)
    traj.record_step(
        StepRecord(
            step_idx=len(traj.steps) + 1,
            tool_name=name,
            arguments=dict(arguments),
            observation=res.observation,
            ok=res.ok,
            cost=res.cost,
            accessed_nodes=list(res.accessed_nodes),
        )
    )
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{call_idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": f"call_{call_idx}",
            "name": name,
            "content": res.observation[:1800],
        }
    )
    return res


def _find_best_ref_para(graph: SciHeteroGraph, target_node_id: str, question: str) -> str | None:
    incoming = graph.get_incoming(target_node_id, [EdgeType.REFERS_TO])
    if not incoming:
        return None
    q_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", question)}
    best_pid = incoming[0][1].node_id
    best_overlap = -1
    for _, src in incoming:
        s_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", src.text)}
        ov = len(q_words & s_words)
        if ov > best_overlap:
            best_overlap = ov
            best_pid = src.node_id
    return best_pid


def _synthesize_one(
    graph: SciHeteroGraph,
    suite: GraphToolSuite,
    row: dict[str, Any],
    reward_cfg: RewardConfig,
) -> dict[str, Any] | None:
    extra = dict(row["extra_info"])
    gt = dict(row["reward_model"]["ground_truth"])
    sample_id = str(extra["sample_id"])
    category = str(extra["category"])
    question = str(extra["query"])
    gold_answer = str(gt["answer"])
    gold_nodes = [str(n) for n in list(gt["gold_nodes"])]
    answer_type = str(gt.get("answer_type", "auto"))

    traj = TrajectoryRecord(query=question)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    step_c = 1

    if category == "L1_table_argmax":
        tab_id = gold_nodes[0]
        pid = tab_id.split("::", 1)[0]
        tab_node = graph.get_node(tab_id)
        if tab_node is None:
            return None
        m = re.search(r"which\s+(.+?)\s+achieves the highest\s+(.+?)\?", question)
        id_hint, metric_hint = (m.group(1), m.group(2)) if m else ("Method", "Score")
        df = grid_to_dataframe(tab_node.metadata.get("parsed_grid") or [])
        id_col, metric_col = _match_df_cols(df, id_hint, metric_hint)

        cap_kw = _extract_keywords(str(tab_node.metadata.get("caption", tab_node.title)), 6)
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{cap_kw} {metric_col}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid},
        )
        step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "query_table_python",
            {"table_node_id": tab_id, "python_code": _argmax_python(id_col, metric_col)},
        )

    elif category == "L1_table_diff":
        tab_id = gold_nodes[0]
        pid = tab_id.split("::", 1)[0]
        tab_node = graph.get_node(tab_id)
        if tab_node is None:
            return None
        m = re.search(r"absolute difference in\s+(.+?)\s+between\s+'(.+?)'\s+and\s+'(.+?)'\?", question)
        if not m:
            return None
        metric_hint, name_a, name_b = m.group(1), m.group(2), m.group(3)
        df = grid_to_dataframe(tab_node.metadata.get("parsed_grid") or [])
        id_col, metric_col = _match_df_cols(df, str(df.columns[0]), metric_hint)

        cap_kw = _extract_keywords(str(tab_node.metadata.get("caption", tab_node.title)), 6)
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{cap_kw} {metric_col}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid},
        )
        step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "query_table_python",
            {"table_node_id": tab_id, "python_code": _diff_python(id_col, metric_col, name_a, name_b)},
        )

    elif category == "L1_equation_lookup":
        eq_id = gold_nodes[0]
        pid = eq_id.split("::", 1)[0]
        q_m = re.search(r'"(.+?)"', question)
        quote = q_m.group(1) if q_m else question
        kw = _extract_keywords(quote, 8)
        res1 = _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": kw, "top_k": 5, "node_types": ["PARAGRAPH"], "paper_id": pid},
        )
        step_c += 1
        ref_para_id = _find_best_ref_para(graph, eq_id, quote)
        hit_paras = [nid for nid in res1.accessed_nodes]
        chosen_para = None
        for hp in hit_paras:
            if any(dst.node_id == eq_id for _, dst in graph.get_outgoing(hp, [EdgeType.REFERS_TO])):
                chosen_para = hp
                break
        if chosen_para:
            _record_tool_turn(suite, traj, messages, step_c, "jump_ref", {"node_id": chosen_para, "direction": "outgoing"})
        elif ref_para_id:
            _record_tool_turn(suite, traj, messages, step_c, "jump_ref", {"node_id": eq_id, "direction": "incoming"})
        else:
            _record_tool_turn(
                suite,
                traj,
                messages,
                step_c,
                "search_nodes",
                {"query": f"{kw} equation", "top_k": 5, "node_types": ["EQUATION"], "paper_id": pid},
            )

    elif category == "L1_figure_grounding":
        fig_id = gold_nodes[0]
        pid = fig_id.split("::", 1)[0]
        fig_node = graph.get_node(fig_id)
        if fig_node is None:
            return None
        q_m = re.search(r'"(.+?)"', question)
        quote = q_m.group(1) if q_m else question
        kw = _extract_keywords(quote, 8)
        res1 = _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": kw, "top_k": 5, "node_types": ["PARAGRAPH"], "paper_id": pid},
        )
        step_c += 1
        chosen_para = None
        for hp in res1.accessed_nodes:
            if any(dst.node_id == fig_id for _, dst in graph.get_outgoing(hp, [EdgeType.REFERS_TO])):
                chosen_para = hp
                break
        if chosen_para:
            _record_tool_turn(suite, traj, messages, step_c, "jump_ref", {"node_id": chosen_para, "direction": "outgoing"})
            step_c += 1
        else:
            cap_kw = _extract_keywords(str(fig_node.metadata.get("caption", fig_node.title)), 6)
            _record_tool_turn(
                suite,
                traj,
                messages,
                step_c,
                "search_nodes",
                {"query": f"{kw} {cap_kw}", "top_k": 5, "node_types": ["FIGURE"], "paper_id": pid},
            )
            step_c += 1
        short_q = _extract_keywords(quote, 10)
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "inspect_figure_vlm",
            {"figure_node_id": fig_id, "question": f"Verify what this figure shows regarding: {short_q}"},
        )

    elif category == "L2_cross_paper_table":
        tab_a, tab_b = gold_nodes[0], gold_nodes[1]
        pid_a, pid_b = tab_a.split("::", 1)[0], tab_b.split("::", 1)[0]
        node_a, node_b = graph.get_node(tab_a), graph.get_node(tab_b)
        if node_a is None or node_b is None:
            return None
        m = re.search(
            r"compare the highest\s+(.+?)\s+of\s+'(.+?)'\s+in.+?with the highest\s+(.+?)\s+of\s+'(.+?)'\s+in",
            question,
        )
        if not m:
            return None
        met_a, ent_a, met_b, ent_b = m.group(1), m.group(2), m.group(3), m.group(4)
        df_a = grid_to_dataframe(node_a.metadata.get("parsed_grid") or [])
        df_b = grid_to_dataframe(node_b.metadata.get("parsed_grid") or [])
        id_a, col_a = _match_df_cols(df_a, str(df_a.columns[0]), met_a)
        id_b, col_b = _match_df_cols(df_b, str(df_b.columns[0]), met_b)

        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{col_a} {_extract_keywords(str(node_a.metadata.get('caption', '')), 5)}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid_a},
        )
        step_c += 1
        exp_res = _record_tool_turn(suite, traj, messages, step_c, "expand_graph", {"node_id": tab_a, "relation": "all"})
        step_c += 1
        if tab_b not in exp_res.accessed_nodes:
            _record_tool_turn(
                suite,
                traj,
                messages,
                step_c,
                "search_nodes",
                {"query": f"{col_b} {_extract_keywords(str(node_b.metadata.get('caption', '')), 5)}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid_b},
            )
            step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "query_table_python",
            {"table_node_id": tab_a, "python_code": _lookup_val_python(id_a, col_a, ent_a)},
        )
        step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "query_table_python",
            {"table_node_id": tab_b, "python_code": _lookup_val_python(id_b, col_b, ent_b)},
        )

    elif category == "L2_citation_hop":
        para_a, tab_b = gold_nodes[0], gold_nodes[1]
        pid_b = tab_b.split("::", 1)[0]
        node_b = graph.get_node(tab_b)
        if node_b is None:
            return None
        m = re.search(r"identify which\s+(.+?)\s+achieves the highest\s+(.+?)\.", question)
        id_hint, met_hint = (m.group(1), m.group(2)) if m else ("Dataset", "Score")
        df_b = grid_to_dataframe(node_b.metadata.get("parsed_grid") or [])
        id_b, col_b = _match_df_cols(df_b, id_hint, met_hint)

        _record_tool_turn(suite, traj, messages, step_c, "expand_graph", {"node_id": para_a, "relation": "citations"})
        step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{col_b} {_extract_keywords(str(node_b.metadata.get('caption', '')), 6)}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid_b},
        )
        step_c += 1
        _record_tool_turn(
            suite,
            traj,
            messages,
            step_c,
            "query_table_python",
            {"table_node_id": tab_b, "python_code": _argmax_python(id_b, col_b)},
        )
    else:
        return None

    cits_json = json.dumps(gold_nodes, ensure_ascii=False)
    final_text = f"<answer>{gold_answer}</answer>\n<citations>{cits_json}</citations>"
    messages.append({"role": "assistant", "content": final_text})

    traj.final_answer = gold_answer
    traj.cited_nodes = gold_nodes
    traj.format_valid = True
    bd = compute_trajectory_reward(
        traj=traj,
        gold_answer=gold_answer,
        gold_nodes=gold_nodes,
        config=reward_cfg,
        answer_type=answer_type,
    )
    if bd.r_ans < 0.99 or bd.evid_f1_valid < 0.99:
        return None

    return {
        "sample_id": sample_id,
        "category": category,
        "messages": messages,
        "tools": GraphToolSuite.get_openai_tool_schemas(),
        "reward_breakdown": bd.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cost-optimal SFT trajectories from sciroute_train.parquet.")
    parser.add_argument("--graph-path", type=Path, default=Path("/workspace/data/processed/sciroute_graph.json"))
    parser.add_argument("--train-parquet", type=Path, default=Path("/workspace/data/processed/sciroute_train.parquet"))
    parser.add_argument("--out-path", type=Path, default=Path("/workspace/data/processed/sciroute_sft_train.jsonl"))
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:24530/v1")
    parser.add_argument("--vlm-cache", type=Path, default=Path("/workspace/cache/vlm_cache.jsonl"))
    parser.add_argument("--reward-config", type=Path, default=Path("/workspace/configs/reward_ours.yaml"))
    args = parser.parse_args()

    graph = SciHeteroGraph.load_json(args.graph_path)
    vlm_client = DiskCachedVLMClient(
        OpenAICompatibleVLMClient(base_url=args.vlm_url, model="Qwen2.5-VL-7B-Instruct"),
        cache_path=args.vlm_cache,
    )
    suite = GraphToolSuite(graph=graph, vlm_client=vlm_client)
    reward_cfg = RewardConfig.from_yaml(args.reward_config)

    df = pd.read_parquet(args.train_parquet)
    records: list[dict[str, Any]] = []
    skipped = 0
    for idx, row in df.iterrows():
        rec = _synthesize_one(graph, suite, row.to_dict(), reward_cfg)
        if rec is None:
            skipped += 1
        else:
            records.append(rec)
        if (idx + 1) % 25 == 0:
            print(f"Processed {idx + 1}/{len(df)} (valid={len(records)}, vlm_api={vlm_client.api_calls}, vlm_hits={vlm_client.cache_hits})")

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cats = Counter(r["category"] for r in records)
    mean_ans = sum(r["reward_breakdown"]["r_ans"] for r in records) / max(len(records), 1)
    mean_f1 = sum(r["reward_breakdown"]["evid_f1_valid"] for r in records) / max(len(records), 1)
    non_fig_vlm = sum(r["reward_breakdown"]["vlm_calls"] for r in records if r["category"] != "L1_figure_grounding")
    print(f"\nSaved {len(records)} SFT trajectories (skipped={skipped}) -> {args.out_path}")
    print(f"Categories: {dict(cats)}")
    print(f"Mean r_ans={mean_ans:.4f}, mean evid_f1_valid={mean_f1:.4f}, non-figure VLM calls={non_fig_vlm}")
    print(f"VLM stats: api_calls={vlm_client.api_calls}, cache_hits={vlm_client.cache_hits}")


if __name__ == "__main__":
    main()
