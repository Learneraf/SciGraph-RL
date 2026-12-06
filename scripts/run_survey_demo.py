"""Two-stage, citation- and claim-checked survey over nine held-out papers."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from scigraph_rl.baselines.b3_react_agent import PromptReActGraphAgent
from scigraph_rl.baselines.llm_client import OpenAICompatibleChatClient
from scigraph_rl.env.graph_env import SciGraphEnv, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.schema import NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.survey.synthesizer import SurveySynthesizer, card_grounding_blocks, verify_survey_claims, compact_evidence_cards, stage2_messages, prompt_token_upper_bound

ROOT = Path(__file__).resolve().parents[1]
TEST_PAPER_IDS = (
    "2304.12244", "2402.07314", "2402.18571", "2410.12096", "2503.09516",
    "2504.20595", "2506.09033", "2608.14575", "2608.25992",
)
SUBTOPIC_QUERIES = [
    (f"Held-out paper {pid}", f"In the unseen paper {pid}, retrieve the main methods and experimental findings. "
     "Use graph search and table Python for quantitative results; inspect figures only when needed. "
     "Cite exact visited graph node IDs and verify every numerical claim against tool outputs.")
    for pid in TEST_PAPER_IDS
]


def gather_offline(graph: SciHeteroGraph, suite: GraphToolSuite, pid: str, query: str) -> TrajectoryRecord:
    """Exercise real graph/table tools without a policy or a fabricated VLM answer."""
    env = SciGraphEnv(suite, max_steps=3)
    env.reset(query)
    result = env.step("search_nodes", {"query": "", "paper_id": pid, "top_k": 5})
    cited = list(result.accessed_nodes) if result.ok else []
    tables = sorted((n for n in graph.iter_nodes() if n.paper_id == pid and n.node_type == NodeType.TABLE
                     and n.metadata.get("parsed_grid")), key=lambda n: n.node_id)
    if tables:
        result = env.step("query_table_python", {
            "table_node_id": tables[0].node_id,
            "python_code": "result = df.head(3).to_dict(orient='records')",
        })
        if result.ok:
            cited.extend(result.accessed_nodes)
    return env.finalize("Offline graph/table evidence collection.", list(dict.fromkeys(cited)))


def grounded_fallback(cards: list[dict]) -> str:
    """Deterministic extractive draft; never manufacture conclusions or values."""
    lines = ["# Grounded Multimodal Literature Survey", "", "## Evidence comparison", "",
             "| Reported evidence | Source |", "| :--- | :--- |"]
    for card in cards:
        # Prefer a compact quantitative row, then textual source content.
        blocks = card_grounding_blocks(card)
        grid = card.get("parsed_grid", [])
        if len(grid) > 1:
            blocks = ["; ".join(f"{h}: {v}" for h, v in zip(grid[0], grid[1]))] + blocks
        for block in blocks:
            excerpt = block.replace("|", " ").replace("\n", " ").replace("[", "(").replace("]", ")")
            # A single source row per card; keep sentence boundaries unambiguous.
            excerpt = excerpt.replace(". ", "; ")
            row = f"| {excerpt} | [{card['node_id']}] |"
            if verify_survey_claims(row, [card])["passed"]:
                lines.append(row)
                break
    lines.extend(["", "## Paper findings", ""])
    for card in cards:
        title = str(card.get("title") or card.get("caption") or "").replace(". ", "; ")
        if title and verify_survey_claims(f"{title} [{card['node_id']}]", [card])["passed"]:
            lines.append(f"{title} [{card['node_id']}]\n")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-path", type=Path, default=ROOT / "data/processed/sciroute_graph.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:24535/v1")
    parser.add_argument("--model", default="policy")
    parser.add_argument("--stage2-base-url", default=None)
    parser.add_argument("--stage2-model", default=None)
    parser.add_argument("--stage2-local-fallback", action="store_true", help="Use deterministic extractive Stage 2, without an API call.")
    parser.add_argument("--dry-run", action="store_true", help="Offline graph/table Stage 1 and deterministic Stage 2; no LLM/VLM requests.")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:24530/v1")
    parser.add_argument("--vlm-cache", type=Path, default=ROOT / "cache/vlm_cache.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-turns", type=int, default=6)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    graph = SciHeteroGraph.load_json(args.graph_path)
    suite = GraphToolSuite(graph) if args.dry_run else GraphToolSuite(
        graph, vlm_client=DiskCachedVLMClient(OpenAICompatibleVLMClient(
            base_url=args.vlm_url, model="Qwen2.5-VL-7B-Instruct"), cache_path=args.vlm_cache))
    chat = None if args.dry_run else OpenAICompatibleChatClient(
        base_url=args.base_url, model=args.model, temperature=0.0, timeout_sec=120.0, max_tokens=2048)
    sections = []
    traces = []
    for pid, (title, query) in zip(TEST_PAPER_IDS, SUBTOPIC_QUERIES):
        meta = graph.get_paper_meta(pid)
        paper_title = meta.title if meta and meta.title else pid
        paper_tables = sorted(
            (n for n in graph.iter_nodes([NodeType.TABLE], paper_id=pid) if n.metadata.get("parsed_grid")),
            key=lambda n: (
                0 if ("::tab:" in n.node_id.lower() and "hyper-parameter" not in str(n.metadata.get("caption") or "").lower()
                      and "search space" not in str(n.metadata.get("caption") or "").lower()) else 1,
                0 if any(k in str(n.metadata.get("caption") or n.title or "").lower()
                         for k in ("accuracy", "result", "performance", "comparison", "score", "ablation")) else 1,
                n.node_id,
            ),
        )
        if paper_tables:
            cap = str(paper_tables[0].metadata.get("caption") or paper_tables[0].title or "").strip()[:140]
            enriched_query = (
                f"In '{paper_title}' ({pid}), according to table '{cap}', use search_nodes (with paper_id='{pid}' "
                f"and node_types=['TABLE']) and query_table_python to extract the top reported method and metric value. "
                f"Return <answer>...</answer> and <citations>[...]</citations> citing only exact visited node IDs."
            )
        else:
            enriched_query = (
                f"In '{paper_title}' ({pid}), retrieve the main experimental findings via search_nodes "
                f"(with paper_id='{pid}'). Return <answer>...</answer> and <citations>[...]</citations> "
                f"citing only exact visited node IDs."
            )
        if args.dry_run:
            traj = gather_offline(graph, suite, pid, enriched_query)
        else:
            traj = PromptReActGraphAgent(SciGraphEnv(suite, max_steps=args.max_turns),
                                        chat_fn=chat, max_turns=args.max_turns).run(enriched_query)
        sections.append((title, traj))
        traces.append({"section": title, "paper_id": pid, "steps": [
            dict(asdict(s), step=s.step_idx, tool=s.tool_name, nodes=s.accessed_nodes) for s in traj.steps],
            "cited_nodes": traj.cited_nodes, "vlm_calls": traj.vlm_calls, "total_cost": traj.total_cost})
        print(f"[Stage 1] {pid}: steps={len(traj.steps)}, citations={len(traj.cited_nodes)}")

    out = SurveySynthesizer(graph).synthesize("Routing, Retrieval and Scientific Reasoning", sections)
    covered = {c["paper_id"] for c in out.evidence_cards}
    missing = sorted(set(TEST_PAPER_IDS) - covered)
    stage1_passed = not out.hallucination_warnings and not missing
    local = args.dry_run or args.stage2_local_fallback
    stage2_url = args.stage2_base_url or args.base_url
    stage2_model = args.stage2_model or args.model
    error = None
    markdown = ""
    prompt_bound = None
    if stage1_passed:
        if local:
            markdown = grounded_fallback(out.evidence_cards)
        else:
            writer = OpenAICompatibleChatClient(base_url=stage2_url, model=stage2_model,
                temperature=0.0, timeout_sec=120.0, max_tokens=4096)
            try:
                compact = compact_evidence_cards(out.evidence_cards, max_prompt_tokens=6000)
                messages = stage2_messages(compact)
                prompt_bound = prompt_token_upper_bound(messages)
                response = writer(messages)
                markdown = response.get("content") or ""
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
    verification = verify_survey_claims(markdown, out.evidence_cards)
    cited_papers = {c["paper_id"] for c in out.evidence_cards if c["node_id"] in verification["substantive_cited_node_ids"]}
    verification["missing_papers"] = sorted(set(TEST_PAPER_IDS) - cited_papers)
    verification["passed"] = verification["passed"] and stage1_passed and not verification["missing_papers"] and error is None
    verification["status"] = "passed" if verification["passed"] else "failed"
    metadata = {
        "stage1": {"mode": "offline_tools" if args.dry_run else "ours_policy", "passed": stage1_passed,
                   "target_papers": list(TEST_PAPER_IDS), "covered_papers": sorted(covered), "missing_papers": missing},
        "stage2": {"mode": "deterministic_local" if local else "openai_compatible", "base_url": stage2_url,
                   "model": stage2_model, "error": error, "prompt_token_upper_bound": prompt_bound, "max_tokens": 4096},
        "claim_verification": verification,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "demo_survey.md").write_text(markdown, encoding="utf-8")
    (args.out_dir / "demo_survey.bib").write_text(out.bibtex, encoding="utf-8")
    payload = {"cost_summary": out.cost_summary, "hallucination_warnings": out.hallucination_warnings,
               "evidence_cards": out.evidence_cards, "section_traces": traces, **metadata}
    (args.out_dir / "demo_evidence_cards.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "demo_verification.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1: {'passed' if stage1_passed else 'failed'}; claim verification: {verification['status']}")
    print(f"Saved demo artifacts -> {args.out_dir}")
    return 0 if verification["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
