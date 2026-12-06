"""Synthesize cost-optimal, grounded multi-turn SFT trajectories on sciroute_train.parquet only."""

from __future__ import annotations

import argparse
import hashlib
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
from scigraph_rl.reward.answer_verifier import verify_answer
try:
    from scripts.build_sciroute_qa import related_figures, has_renderable_image, CLEAN_LABEL_BAD, CLEAN_LABEL_FORBIDDEN
except ModuleNotFoundError:
    from build_sciroute_qa import related_figures, has_renderable_image, CLEAN_LABEL_BAD, CLEAN_LABEL_FORBIDDEN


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
    # Keep the builder's length/ASCII/markup/aggregate and first-duplicate rules.
    # repr safely escapes arbitrary column names and the forbidden backslash.
    bad = CLEAN_LABEL_BAD
    forbidden = CLEAN_LABEL_FORBIDDEN
    return (
        f"bad = {bad!r}\n"
        f"forbidden = {forbidden!r}\n"
        f"labels = df[{id_col!r}].astype(str).str.strip()\n"
        "valid = labels.apply(lambda s: 2 <= len(s) <= 50 and s.lower() not in bad "
        "and not any(c in s for c in forbidden) "
        "and any(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' for c in s))\n"
        f"sub = df[valid & df[{metric_col!r}].notna() & df[{metric_col!r}].apply(lambda v: v is not None and math.isfinite(float(v)))]" + "\n"
        f"sub = sub[~sub[{id_col!r}].astype(str).str.strip().duplicated()]\n"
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


def exploration_candidates(graph: SciHeteroGraph, gold_nodes: list[str]) -> list[str]:
    """Real same-paper figures grounded by table context or paragraph references."""
    candidates = []
    for node_id in gold_nodes:
        node = graph.get_node(node_id)
        if node is None:
            continue
        if node.node_type == NodeType.TABLE:
            candidates.extend(f.node_id for f in related_figures(graph, node))
        paragraphs = [node] if node.node_type == NodeType.PARAGRAPH else [
            p for _, p in graph.get_incoming(node_id, [EdgeType.REFERS_TO])
        ]
        for paragraph in paragraphs:
            for _, figure in graph.get_outgoing(paragraph.node_id, [EdgeType.REFERS_TO]):
                if figure.node_type == NodeType.FIGURE and figure.paper_id == node.paper_id and has_renderable_image(
                    figure.metadata.get("image_paths", [])
                ):
                    candidates.append(figure.node_id)
        # Cross-validation may use another experiment/diagram in the same paper;
        # it need not be numerically equivalent (dual-modal tasks use audited pairs).
        stop = set("the and for with from this that which are was were has have been using used use based method methods model models proposed paper results performance comparison figure table our their these those between different shown shows show also into more than not can all over data training test evaluation text vision score scores".split())
        def keywords(text: str) -> set[str]:
            return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text)} - stop
        context = " ".join([str(node.metadata.get("caption", node.text))] + [p.text for p in paragraphs])
        context_words = keywords(context)
        for figure in graph.iter_nodes([NodeType.FIGURE], paper_id=node.paper_id):
            words = keywords(str(figure.metadata.get("caption", figure.text)))
            if len(words & context_words) >= 2 and has_renderable_image(
                figure.metadata.get("image_paths", [])
            ):
                candidates.append(figure.node_id)
    return list(dict.fromkeys(candidates))


def _synthesize_one(
    graph: SciHeteroGraph,
    suite: GraphToolSuite,
    row: dict[str, Any],
    reward_cfg: RewardConfig,
    mode: str = "clean",
    explore: bool | None = None,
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
    if mode not in {"clean", "exploratory"}:
        raise ValueError(f"Unknown SFT mode: {mode}")
    draw = int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16) / 2**32
    open_search = draw < 0.40
    tool_results = []
    def record(*args: Any, **kwargs: Any) -> Any:
        # Arguments are copied: never mutate shared task data.
        values = list(args)
        name = values[4]
        arguments = dict(values[5])
        if name == "search_nodes" and open_search:
            arguments.pop("paper_id", None)
        values[3] = len(traj.steps) + 1
        values[5] = arguments
        result = _record_tool_turn(*values, **kwargs)
        tool_results.append((name, result))
        return result

    if category in {"L1_table_argmax", "L1_dual_modal"}:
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
        record(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{cap_kw} {metric_col}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid},
        )
        step_c += 1
        record(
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
        record(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{cap_kw} {metric_col}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid},
        )
        step_c += 1
        record(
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
        res1 = record(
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
            record(suite, traj, messages, step_c, "jump_ref", {"node_id": chosen_para, "direction": "outgoing"})
        elif ref_para_id:
            record(suite, traj, messages, step_c, "jump_ref", {"node_id": eq_id, "direction": "incoming"})
        else:
            record(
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
        res1 = record(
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
            record(suite, traj, messages, step_c, "jump_ref", {"node_id": chosen_para, "direction": "outgoing"})
            step_c += 1
        else:
            cap_kw = _extract_keywords(str(fig_node.metadata.get("caption", fig_node.title)), 6)
            record(
                suite,
                traj,
                messages,
                step_c,
                "search_nodes",
                {"query": f"{kw} {cap_kw}", "top_k": 5, "node_types": ["FIGURE"], "paper_id": pid},
            )
            step_c += 1
        short_q = _extract_keywords(quote, 10)
        record(
            suite,
            traj,
            messages,
            step_c,
            "inspect_figure_vlm",
            {"figure_node_id": fig_id, "question": f"Verify what this figure shows regarding: {short_q}"},
        )

    elif category == "L2_cross_paper_table":
        tab_a, tab_b = gold_nodes[:2]
        node_a, node_b = graph.get_node(tab_a), graph.get_node(tab_b)
        if node_a is None or node_b is None:
            return None
        task = dict(extra.get("task_metadata") or {})
        specs = task.get("table_specs")
        if specs is None or len(specs) == 0:
            m = re.search(r"compare the highest\s+(.+?)\s+of\s+'(.+?)'\s+in.+?with the highest\s+(.+?)\s+of\s+'(.+?)'\s+in", question)
            if not m:
                return None
            specs = [{"metric_col": m[1], "name": m[2]}, {"metric_col": m[3], "name": m[4]}]
        df_a = grid_to_dataframe(node_a.metadata.get("parsed_grid") or [])
        df_b = grid_to_dataframe(node_b.metadata.get("parsed_grid") or [])
        id_a, col_a = _match_df_cols(df_a, str(df_a.columns[0]), specs[0]["metric_col"])
        id_b, col_b = _match_df_cols(df_b, str(df_b.columns[0]), specs[1]["metric_col"])
        record(suite, traj, messages, step_c, "search_nodes",
               {"query": _extract_keywords(node_a.title + " " + question), "top_k": 5, "node_types": ["TABLE"], "paper_id": node_a.paper_id})
        record(suite, traj, messages, step_c, "expand_graph", {"node_id": f"{node_a.paper_id}::paper", "relation": "all"})
        # Read one operand from a real table observation, then compute the final
        # difference in a single table call. Every table step returns the gold answer.
        observation = record(suite, traj, messages, step_c, "jump_ref", {"node_id": tab_a})
        val_a = float(df_a.loc[df_a[id_a].astype(str).str.strip() == specs[0]["name"], col_a].dropna().iloc[0])
        if specs[0]["name"] not in observation.observation or not any(
            token in observation.observation for token in (str(val_a), f"{val_a:g}")
        ):
            return None
        record(suite, traj, messages, step_c, "search_nodes",
               {"query": specs[1]["metric_col"], "top_k": 5, "node_types": ["TABLE"], "paper_id": node_b.paper_id})
        code = _lookup_val_python(id_b, col_b, specs[1]["name"]).replace("result =", "value =", 1)
        code += f"\nresult = round(abs(value - {val_a!r}), 4)"
        record(suite, traj, messages, step_c, "query_table_python", {"table_node_id": tab_b, "python_code": code})

    elif category == "L2_citation_hop":
        para_a, tab_b = gold_nodes[0], gold_nodes[1]
        pid_b = tab_b.split("::", 1)[0]
        node_b = graph.get_node(tab_b)
        if node_b is None:
            return None
        task = dict(extra.get("task_metadata") or {})
        m = re.search(r"identify which\s+(.+?)\s+achieves the highest\s+(.+?)\.", question)
        id_hint, met_hint = (task["id_col"], task["metric_col"]) if task.get("metric_col") else ((m.group(1), m.group(2)) if m else ("Dataset", "Score"))
        df_b = grid_to_dataframe(node_b.metadata.get("parsed_grid") or [])
        id_b, col_b = _match_df_cols(df_b, id_hint, met_hint)

        para_node = graph.get_node(para_a)
        if para_node is None:
            return None
        record(suite, traj, messages, step_c, "search_nodes", {
            "query": _extract_keywords(para_node.text), "top_k": 5,
            "node_types": ["PARAGRAPH"], "paper_id": para_node.paper_id,
        })
        record(suite, traj, messages, step_c, "expand_graph", {"node_id": para_a, "relation": "citations"})
        step_c += 1
        record(
            suite,
            traj,
            messages,
            step_c,
            "search_nodes",
            {"query": f"{col_b} {_extract_keywords(str(node_b.metadata.get('caption', '')), 6)}", "top_k": 5, "node_types": ["TABLE"], "paper_id": pid_b},
        )
        step_c += 1
        operation = task.get("operation", "argmax")
        if operation == "diff":
            code = _diff_python(id_b, col_b, *task["row_names"][:2])
        elif operation == "lookup":
            code = _lookup_val_python(id_b, col_b, task["row_names"][0])
        else:
            code = _argmax_python(id_b, col_b)
        record(suite, traj, messages, step_c, "query_table_python", {"table_node_id": tab_b, "python_code": code})
    else:
        return None

    if mode == "exploratory" and category != "L1_figure_grounding":
        explore_draw = int(hashlib.sha256(("explore:" + sample_id).encode()).hexdigest()[:8], 16) / 2**32
        candidates = exploration_candidates(graph, gold_nodes)
        selected = explore if explore is not None else explore_draw < 0.35
        if selected and candidates:
            record(suite, traj, messages, step_c, "inspect_figure_vlm", {
                "figure_node_id": candidates[0],
                "question": f"Cross-check this paper's experimental figure against the table evidence for: {question}",
            })
    # Never admit a failed tool observation or a table result inferred from gold text.
    for name, result in tool_results:
        if not result.ok:
            return None
        if name == "query_table_python" and ("result" not in result.meta or verify_answer(
            result.meta["result"], gold_answer, answer_type=answer_type,
        ) < 0.99):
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
        "mode": mode,
        "open_search": open_search,
        "messages": messages,
        "tools": GraphToolSuite.get_openai_tool_schemas(),
        "reward_breakdown": bd.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cost-optimal SFT trajectories from sciroute_train.parquet.")
    parser.add_argument("--graph-path", type=Path, default=Path("/workspace/data/processed/sciroute_train_graph.json"))
    parser.add_argument("--train-parquet", type=Path, default=Path("/workspace/data/processed/sciroute_train.parquet"))
    parser.add_argument("--out-path", type=Path, default=Path("/workspace/data/processed/sciroute_sft_train.jsonl"))
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:24530/v1")
    parser.add_argument("--vlm-cache", type=Path, default=Path("/workspace/cache/vlm_cache.jsonl"))
    parser.add_argument("--reward-config", type=Path, default=Path("/workspace/configs/reward_ours.yaml"))
    parser.add_argument("--mode", choices=["clean", "exploratory"], default="clean")
    parser.add_argument("--frozen-test-path", type=Path, default=Path(__file__).resolve().parents[1] / "data/processed/sciroute_test.jsonl")
    args = parser.parse_args()

    protected = {Path(__file__).resolve().parents[1] / "data/processed" / name for name in (
        "sciroute_test.jsonl", "sciroute_graph.json", "ood_m3sciqa_test.jsonl", "ood_m3sciqa_graph.json",
        "ood_paperscope_test.jsonl", "ood_paperscope_graph.json")}
    if args.out_path.resolve() in {p.resolve() for p in protected} | {args.graph_path.resolve(), args.frozen_test_path.resolve(), args.train_parquet.resolve()}:
        raise ValueError("Refusing to overwrite frozen/input data with SFT trajectories")
    graph = SciHeteroGraph.load_json(args.graph_path)
    frozen_test_pids = {str(pid) for line in args.frozen_test_path.read_text(encoding="utf-8").splitlines()
                        if line.strip() for pid in json.loads(line)["paper_ids"]}
    graph_pids = {p.paper_id for p in graph.list_papers()}
    if len(graph_pids) != 28 or graph_pids & frozen_test_pids:
        raise ValueError("SFT requires the induced graph containing exactly 28 training papers and zero frozen test papers")
    if any(n.paper_id not in graph_pids and n.node_type != NodeType.BENCHMARK for n in graph.iter_nodes()):
        raise ValueError("Non-training node found in SFT graph")
    vlm_client = DiskCachedVLMClient(
        OpenAICompatibleVLMClient(base_url=args.vlm_url, model="Qwen2.5-VL-7B-Instruct"),
        cache_path=args.vlm_cache,
    )
    suite = GraphToolSuite(graph=graph, vlm_client=vlm_client)
    reward_cfg = RewardConfig.from_yaml(args.reward_config)

    df = pd.read_parquet(args.train_parquet)
    exploration_ids: set[str] = set()
    if args.mode == "exploratory":
        non_figure = [r for r in df.to_dict("records") if r["extra_info"]["category"] != "L1_figure_grounding"]
        eligible = [str(r["extra_info"]["sample_id"]) for r in non_figure
                    if exploration_candidates(graph, list(r["reward_model"]["ground_truth"]["gold_nodes"]))]
        eligible.sort(key=lambda sid: hashlib.sha256(("explore:" + sid).encode()).hexdigest())
        target = round(len(non_figure) * 0.35)
        exploration_ids = set(eligible[:target])
        print(f"Exploratory plan: {len(exploration_ids)}/{len(non_figure)} non-figure trajectories; target={target}, grounded eligible={len(eligible)}")
        if len(eligible) < target:
            raise ValueError("Insufficient real related figures for the fixed 35% exploratory ratio; refusing to insert unrelated images")
    records: list[dict[str, Any]] = []
    skipped = 0
    for idx, row in df.iterrows():
        rec = _synthesize_one(graph, suite, row.to_dict(), reward_cfg, mode=args.mode, explore=str(row["extra_info"]["sample_id"]) in exploration_ids)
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
