"""Run end-to-end verified multimodal literature survey synthesis on 9 held-out unseen papers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scigraph_rl.baselines.b3_react_agent import PromptReActGraphAgent
from scigraph_rl.baselines.llm_client import OpenAICompatibleChatClient
from scigraph_rl.env.graph_env import SciGraphEnv, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.survey.synthesizer import SurveySynthesizer


SUBTOPIC_QUERIES: list[tuple[str, str]] = [
    (
        "1. RL-Trained Routing & Search Agents (2506.09033, 2503.09516)",
        "Using the unseen papers 'Router-R1: Teaching LLMs Multi-Round Routing and Aggregation via Reinforcement Learning' (2506.09033) "
        "and 'Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning' (2503.09516), "
        "compare their RL formulations, key experimental table findings, and architectural mechanisms, citing exact graph node IDs.",
    ),
    (
        "2. Hardware-Aware & Online Quality-Cost Routing (2608.14575, 2608.25992)",
        "Using the unseen papers 'HW-Router: Hardware-Aware Routing for Scalable Multi-LLM Serving' (2608.14575) and "
        "'ProgRouter: Online Progress-Guided Orchestration for Multi-Agent LLM Workflows under Quality-Cost Tradeoffs' (2608.25992), "
        "summarize their main routing results and quality-cost findings, citing verified TABLE/FIGURE/PARAGRAPH nodes.",
    ),
    (
        "3. Reasoning-Intensive Retrieval & Multi-Objective Alignment (2504.20595, 2402.18571)",
        "Using 'ReasonIR: Training Retrievers for Reasoning Tasks' (2504.20595) and "
        "'Arithmetic Control of LLMs for Diverse User Preferences: Directional Preference Alignment with Multi-Objective Rewards' (2402.18571), "
        "compare the reported retrieval and alignment findings across tables/figures and cite verified graph node IDs.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate end-to-end verified survey deliverables from Ours policy.")
    parser.add_argument("--graph-path", type=Path, default=Path("/workspace/data/processed/sciroute_graph.json"))
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:24535/v1")
    parser.add_argument("--model", type=str, default="policy")
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:24530/v1")
    parser.add_argument("--vlm-cache", type=Path, default=Path("/workspace/cache/vlm_cache.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/results"))
    parser.add_argument("--max-turns", type=int, default=6)
    args = parser.parse_args()

    graph = SciHeteroGraph.load_json(args.graph_path)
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
    suite = GraphToolSuite(graph=graph, vlm_client=vlm_client)

    sections: list[tuple[str, TrajectoryRecord]] = []
    traces: list[dict] = []
    for title, query in SUBTOPIC_QUERIES:
        env = SciGraphEnv(tool_suite=suite, max_steps=args.max_turns)
        agent = PromptReActGraphAgent(env=env, chat_fn=chat_client, max_turns=args.max_turns)
        traj = agent.run(query)
        sections.append((title, traj))
        traces.append(
            {
                "section": title,
                "steps": [
                    {"step": s.step_idx, "tool": s.tool_name, "ok": s.ok, "cost": s.cost, "nodes": s.accessed_nodes[:4]}
                    for s in traj.steps
                ],
                "cited_nodes": traj.cited_nodes,
                "vlm_calls": traj.vlm_calls,
                "total_cost": round(traj.total_cost, 4),
            }
        )
        print(f"[Survey Demo] {title}: steps={len(traj.steps)}, vlm={traj.vlm_calls}, cits={len(traj.cited_nodes)}")

    out = SurveySynthesizer(graph).synthesize(
        topic="Cost-Aware LLM Routing and Reasoning-Intensive Retrieval (Held-Out Unseen Papers)",
        sections=sections,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "demo_survey.md").write_text(out.markdown, encoding="utf-8")
    (args.out_dir / "demo_survey.bib").write_text(out.bibtex, encoding="utf-8")
    (args.out_dir / "demo_evidence_cards.json").write_text(
        json.dumps(
            {
                "cost_summary": out.cost_summary,
                "hallucination_warnings": out.hallucination_warnings,
                "evidence_cards": out.evidence_cards,
                "section_traces": traces,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Saved demo_survey.{md,bib} and demo_evidence_cards.json ->", args.out_dir)
    print("Cost summary:", json.dumps(out.cost_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
