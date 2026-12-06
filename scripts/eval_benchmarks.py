"""Unified benchmark evaluation harness for B1, B2(k=1..3), B3, B5(SFT), B4(Uniform GRPO), Ours, and Ablations."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import hashlib
import subprocess
import sys
import shlex
from datetime import datetime, timezone
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scigraph_rl.baselines.b1_text_rag import FlatTextRAGBaseline
from scigraph_rl.baselines.b2_late_fusion import StaticMultimodalLateFusionBaseline
from scigraph_rl.baselines.b3_react_agent import PromptReActGraphAgent
from scigraph_rl.baselines.llm_client import OpenAICompatibleChatClient, MeteredVLMClient, track_usage
from scigraph_rl.benchmarks.m3sciqa_loader import BenchmarkSample, evaluate_m3sciqa_retrieval
from scigraph_rl.benchmarks.paperscope_loader import evaluate_paperscope
from scigraph_rl.env.graph_env import SciGraphEnv, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import EdgeType, NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.answer_verifier import verify_answer
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward


def _strip_structural_edges(graph: SciHeteroGraph) -> SciHeteroGraph:
    """Ablation helper removing all REFERS_TO, CITES, and EVALUATES_ON structural edges."""
    payload = graph.to_dict()
    kept_types = {EdgeType.CONTAINS.value, EdgeType.NEXT.value}
    payload["edges"] = [e for e in payload["edges"] if e.get("edge_type") in kept_types]
    return SciHeteroGraph.from_dict(payload)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_ranked_papers(traj: TrajectoryRecord) -> list[str]:
    ranked: list[str] = []
    seen: set[str] = set()
    # Old serialized trajectories may lack the new field; recover order from
    # recorded retrieval observations, never from unordered set iteration.
    ordered = list(traj.visited_nodes_ordered)
    if not ordered:
        ordered = [nid for step in traj.steps if step.ok for nid in step.accessed_nodes]
    for nid in list(traj.cited_nodes) + ordered:
        pid = nid.split("::", 1)[0] if "::" in nid else nid
        if pid and pid != "GLOBAL" and pid not in seen:
            seen.add(pid)
            ranked.append(pid)
    return ranked


def _run_one_item_unmetered(
    method: str,
    graph: SciHeteroGraph,
    retriever: HybridNodeRetriever,
    vlm_client: DiskCachedVLMClient,
    chat_client: OpenAICompatibleChatClient,
    item: dict[str, Any],
    max_turns: int,
) -> tuple[dict[str, Any], TrajectoryRecord]:
    query = item["question"]
    if method in {"b1", "b1_fulltext"}:
        agent = FlatTextRAGBaseline(graph=graph, chat_fn=chat_client, retriever=retriever, top_k=6, fulltext=method == "b1_fulltext")
        traj = agent.run(query)
    elif method.startswith("b2_k"):
        k_fig = int(method.split("b2_k", 1)[1])
        agent = StaticMultimodalLateFusionBaseline(
            graph=graph,
            chat_fn=chat_client,
            vlm_client=vlm_client,
            retriever=retriever,
            top_k_text=6,
            top_k_figures=k_fig,
        )
        traj = agent.run(query)
    else:
        suite = GraphToolSuite(graph=graph, retriever=retriever, vlm_client=vlm_client)
        env = SciGraphEnv(tool_suite=suite, max_steps=max_turns)
        agent = PromptReActGraphAgent(env=env, chat_fn=chat_client, max_turns=max_turns)
        traj = agent.run(query)
    return item, traj



def _run_one_item(method, graph, retriever, vlm_client, chat_client, item, max_turns):
    start = time.perf_counter()
    with track_usage() as usage:
        result, traj = _run_one_item_unmetered(
            method, graph, retriever, MeteredVLMClient(vlm_client), chat_client, item, max_turns)
    traj.latency_sec = time.perf_counter() - start
    traj.vlm_latency_sec = usage.vlm_latency_sec
    traj.token_usage_complete = usage.complete
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        setattr(traj, key, getattr(usage, key) if usage.complete else None)
    return result, traj


def m3sciqa_answer_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    exact = [r for r in records if r["answer_type"] == "exact"]
    opened = [r for r in records if r["answer_type"] == "token_f1"]
    average = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 4) if rows else None
    mixed = average(records, "acc")
    return {"mixed_answer_score": mixed, "accuracy": mixed,
            "exact_match_acc": average(exact, "exact_match"), "exact_count": len(exact),
            "token_f1_open": average(opened, "token_f1"), "token_f1_count": len(opened),
            "token_f1": average(records, "token_f1")}


def build_provenance(args, dataset_paths: dict[str, Path]) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    def git(*arguments):
        try:
            return subprocess.check_output(["git", "-C", str(root), *arguments], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None,
            "command": shlex.join([sys.executable, *sys.argv]),
            "checkpoint_path": str(args.checkpoint_path) if args.checkpoint_path else None,
            "model": args.model, "reward_config": str(args.reward_config),
            "reward_config_sha256": hashlib.sha256(args.reward_config.read_bytes()).hexdigest(),
            "max_turns": args.max_turns, "workers": args.workers,
            "dataset_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in sorted(dataset_paths.items())},
            "timestamp_utc": datetime.now(timezone.utc).isoformat()}

def _eval_dataset(
    dataset_name: str,
    method: str,
    graph: SciHeteroGraph,
    items: list[dict[str, Any]],
    vlm_client: DiskCachedVLMClient,
    chat_client: OpenAICompatibleChatClient,
    reward_cfg: RewardConfig,
    max_turns: int,
    workers: int,
) -> dict[str, Any]:
    t0 = time.time()
    fulltext_types = [NodeType.PAPER, NodeType.SECTION, NodeType.PARAGRAPH,
                      NodeType.TABLE, NodeType.EQUATION, NodeType.FIGURE]
    retriever = HybridNodeRetriever(graph, index_node_types=fulltext_types if method == "b1_fulltext" else None)
    results: list[tuple[dict[str, Any], TrajectoryRecord]] = [None] * len(items)  # type: ignore[list-item]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fut_to_idx = {
            pool.submit(_run_one_item, method, graph, retriever, vlm_client, chat_client, it, max_turns): idx
            for idx, it in enumerate(items)
        }
        done = 0
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done += 1
            if done % 15 == 0 or done == len(items):
                print(f"[{method} | {dataset_name}] {done}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)

    per_item: list[dict[str, Any]] = []
    agg_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item, traj in results:
        gold_ans = item["answer"]
        gold_nodes = item.get("gold_nodes", [])
        if item.get("alternative_gold_nodes"):
            valid = set(traj.cited_nodes) & traj.visited_nodes
            gold_nodes = max([gold_nodes] + item["alternative_gold_nodes"],
                             key=lambda group: len(valid & set(group)) / max(len(set(group)), 1))
        ans_type = item.get("answer_type", "auto")
        bd = compute_trajectory_reward(
            traj=traj,
            gold_answer=gold_ans,
            gold_nodes=gold_nodes,
            config=reward_cfg,
            answer_type=ans_type,
        )
        token_f1 = verify_answer(traj.final_answer, gold_ans, answer_type="token_f1")
        ranked_papers = _extract_ranked_papers(traj)
        rec = {
            "sample_id": item["sample_id"],
            "category": item["category"],
            "pred_answer": traj.final_answer,
            "gold_answer": gold_ans,
            "cited_nodes": traj.cited_nodes,
            "visited_nodes": list(traj.visited_nodes_ordered),
            "visited_nodes_ordered": list(traj.visited_nodes_ordered),
            "answer_type": ans_type,
            "exact_match": verify_answer(traj.final_answer, gold_ans, answer_type="exact"),
            "latency_sec": traj.latency_sec,
            "vlm_latency_sec": traj.vlm_latency_sec,
            "prompt_tokens": traj.prompt_tokens,
            "completion_tokens": traj.completion_tokens,
            "total_tokens": traj.total_tokens,
            "token_usage_complete": traj.token_usage_complete,
            "ranked_papers": ranked_papers,
            "steps": len(traj.steps),
            "graph_calls": traj.graph_calls,
            "table_calls": traj.table_calls,
            "vlm_calls": traj.vlm_calls,
            "total_cost": round(traj.total_cost, 4),
            "format_valid": traj.format_valid,
            "acc": bd.r_ans,
            "token_f1": round(token_f1, 4),
            "evid_recall": bd.evid_recall_visited,
            "evid_f1": bd.evid_f1_valid,
            "reward_ours": bd.total,
        }
        per_item.append(rec)
        agg_cat[item["category"]].append(rec)

    n = max(len(per_item), 1)
    summary: dict[str, Any] = {
        "num_samples": len(per_item),
        "elapsed_sec": round(time.time() - t0, 2),
        "accuracy": round(sum(r["acc"] for r in per_item) / n, 4),
        "token_f1": round(sum(r["token_f1"] for r in per_item) / n, 4),
        "evid_recall": round(sum(r["evid_recall"] for r in per_item) / n, 4),
        "evid_f1": round(sum(r["evid_f1"] for r in per_item) / n, 4),
        "format_valid_rate": round(sum(1.0 for r in per_item if r["format_valid"]) / n, 4),
        "avg_steps": round(sum(r["steps"] for r in per_item) / n, 4),
        "avg_graph_calls": round(sum(r["graph_calls"] for r in per_item) / n, 4),
        "avg_table_calls": round(sum(r["table_calls"] for r in per_item) / n, 4),
        "avg_vlm_calls": round(sum(r["vlm_calls"] for r in per_item) / n, 4),
        "avg_cost": round(sum(r["total_cost"] for r in per_item) / n, 4),
        "avg_reward_ours": round(sum(r["reward_ours"] for r in per_item) / n, 4),
        "by_category": {},
    }
    for key in ("latency_sec", "vlm_latency_sec", "prompt_tokens", "completion_tokens", "total_tokens"):
        known = [r[key] for r in per_item if r[key] is not None]
        summary[f"avg_{key}"] = sum(known) / len(known) if known else None
        summary[f"{key}_count"] = len(known)
    summary["token_usage_complete"] = all(r["token_usage_complete"] for r in per_item)
    for cat, rows in sorted(agg_cat.items()):
        m = len(rows)
        summary["by_category"][cat] = {
            "count": m,
            "accuracy": round(sum(r["acc"] for r in rows) / m, 4),
            "token_f1": round(sum(r["token_f1"] for r in rows) / m, 4),
            "evid_f1": round(sum(r["evid_f1"] for r in rows) / m, 4),
            "avg_vlm_calls": round(sum(r["vlm_calls"] for r in rows) / m, 4),
            "avg_cost": round(sum(r["total_cost"] for r in rows) / m, 4),
        }

    # Add dataset-specific retrieval metrics for M3SciQA / PaperScope
    if dataset_name == "m3sciqa":
        summary.update(m3sciqa_answer_metrics(per_item))
        samples = [
            BenchmarkSample(
                sample_id=it["sample_id"],
                dataset="m3sciqa",
                sub_task=it["category"],
                question=it["question"],
                answer=it["answer"],
                gold_papers=it.get("gold_papers", []),
                gold_nodes=it.get("gold_nodes", []),
                anchor_paper=it.get("anchor_paper", ""),
            )
            for it in items
        ]
        ret = evaluate_m3sciqa_retrieval([r["ranked_papers"] for r in per_item], samples, ks=(1, 3, 5))
        summary.update(ret)
    elif dataset_name in {"paperscope", "paperscope_v2"}:
        samples = [
            BenchmarkSample(
                sample_id=it["sample_id"],
                dataset="paperscope_corpus_1",
                sub_task=it["category"],
                question=it["question"],
                answer=it["answer"],
                gold_papers=it.get("gold_papers", []),
            )
            for it in items
        ]
        ps_metrics = evaluate_paperscope(
            [r["pred_answer"] for r in per_item],
            [r["ranked_papers"] for r in per_item],
            samples,
        )
        summary.update(ps_metrics)
        summary["index_scope"] = ("corpus titles + unsupervised title-term hubs only" if dataset_name == "paperscope_v2"
                                  else "restricted title + concept hubs; multi-document retrieval, not full-text QA")

    return {"summary": summary, "predictions": per_item}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SciGraph-RL baselines and trained policies.")
    parser.add_argument(
        "--method",
        required=True,
        choices=["b1", "b1_fulltext", "b2_k1", "b2_k2", "b2_k3", "b3", "b5_sft", "b4_grpo", "ours_grpo", "ours_g12", "ours_no_edges", "b4_matched", "b4_simplified", "b5_clean", "b5_exploratory", "ours_g15"],
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:24535/v1")
    parser.add_argument("--model", type=str, default="policy")
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:24530/v1")
    parser.add_argument("--vlm-cache", type=Path, default=Path("/workspace/cache/vlm_cache.jsonl"))
    parser.add_argument("--data-dir", type=Path, default=Path("/workspace/data/processed"))
    parser.add_argument("--reward-config", type=Path, default=Path("/workspace/configs/reward_ours.yaml"))
    parser.add_argument("--datasets", type=str, default="sciroute")
    parser.add_argument("--checkpoint-path", type=Path, default=None,
                        help="Checkpoint actually served by the policy endpoint; recorded for provenance.")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-path", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out_path or Path(f"/workspace/results/eval_{args.method}.json")
    vlm_client = DiskCachedVLMClient(
        OpenAICompatibleVLMClient(base_url=args.vlm_url, model="Qwen2.5-VL-7B-Instruct"),
        cache_path=args.vlm_cache,
    )
    chat_client = OpenAICompatibleChatClient(
        base_url=args.base_url,
        model=args.model,
        temperature=0.0,
        timeout_sec=120.0,
        max_tokens=1024,
    )
    reward_cfg = RewardConfig.from_yaml(args.reward_config)

    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    output: dict[str, Any] = {
        "method": args.method,
        "model": args.model,
        "datasets": {},
    }

    dataset_files = {
        "sciroute": ("sciroute_graph.json", "sciroute_test.jsonl"),
        "sciroute_dual_visual": ("sciroute_graph.json", "sciroute_test_dual_visual.jsonl"),
        "sciroute_v2": ("sciroute_graph.json", "sciroute_test_v2.jsonl"),
        "sciroute_dual_visual_v2": ("sciroute_graph.json", "sciroute_test_dual_visual_v2.jsonl"),
        "sciroute_vision_mandatory_v2": ("sciroute_graph.json", "sciroute_test_vision_mandatory_v2.jsonl"),
        "m3sciqa": ("ood_m3sciqa_graph.json", "ood_m3sciqa_test.jsonl"),
        "paperscope": ("ood_paperscope_graph.json", "ood_paperscope_test.jsonl"),
        "paperscope_v2": ("ood_paperscope_graph_v2.json", "ood_paperscope_test_v2.jsonl"),
    }
    unknown = set(selected) - dataset_files.keys()
    if unknown:
        parser.error(f"Unknown datasets: {sorted(unknown)}")
    paths = {}
    for name in selected:
        graph_file, test_file = dataset_files[name]
        paths[f"{name}:graph"] = args.data_dir / graph_file
        paths[f"{name}:test"] = args.data_dir / test_file
    output["provenance"] = build_provenance(args, paths)
    for name in selected:
        graph_file, test_file = dataset_files[name]
        graph = SciHeteroGraph.load_json(args.data_dir / graph_file)
        if name.endswith("v2") and name.startswith("sciroute"):
            # Expand evidence in memory for v2; the frozen graph is never rewritten.
            from scigraph_rl.graph.latex_macros import expanded_grid, clean_expanded, paper_macros
            for node in graph.iter_nodes():
                macros = paper_macros(node.paper_id)
                node.text = clean_expanded(node.text, macros)
                if node.metadata.get("parsed_grid"):
                    node.metadata["parsed_grid"] = expanded_grid(node)
                for key in ("markdown", "caption"):
                    if key in node.metadata:
                        node.metadata[key] = clean_expanded(node.metadata[key], macros)
        if args.method == "ours_no_edges":
            graph = _strip_structural_edges(graph)
        output["datasets"][name] = _eval_dataset(
            name, args.method, graph, _load_jsonl(args.data_dir / test_file),
            vlm_client, chat_client, reward_cfg, args.max_turns, args.workers)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Saved evaluation results -> {out_path} ===")
    for ds_name, ds_res in output["datasets"].items():
        print(ds_name, json.dumps(ds_res["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
