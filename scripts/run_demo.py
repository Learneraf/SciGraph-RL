"""Self-contained offline smoke demo for SciGraph-RL (graph -> MDP -> reward -> survey)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from scigraph_rl.baselines.b1_text_rag import FlatTextRAGBaseline
from scigraph_rl.baselines.b2_late_fusion import StaticMultimodalLateFusionBaseline
from scigraph_rl.baselines.b3_react_agent import PromptReActGraphAgent
from scigraph_rl.env.graph_env import SciGraphEnv, StepRecord, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, MockVLMClient
from scigraph_rl.graph.latex_builder import LatexGraphBuilder
from scigraph_rl.graph.schema import PaperMeta
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward
from scigraph_rl.survey.synthesizer import SurveySynthesizer


def _create_dummy_png(path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 180), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 300, 160], outline=(30, 64, 175), width=2)
    draw.line([(40, 140), (140, 85), (260, 45)], fill=(220, 38, 38), width=3)
    draw.text((35, 30), label, fill=(15, 23, 42))
    img.save(path)


def _create_synthetic_corpus(root: Path) -> tuple[LatexGraphBuilder, list[tuple[str, Path, PaperMeta]]]:
    p1 = root / "2406.18665"
    p2 = root / "2403.12031"
    p1.mkdir(parents=True, exist_ok=True)
    p2.mkdir(parents=True, exist_ok=True)

    _create_dummy_png(p1 / "figs" / "pareto.png", "RouteLLM Cost-Quality Pareto")
    _create_dummy_png(p2 / "figs" / "routerbench_curve.png", "RouterBench PGR Curve")

    (p1 / "refs.bib").write_text(
        """
@article{hu2024routerbench,
  title={RouterBench: A Benchmark for Multi-LLM Routing System},
  author={Qitian Jason Hu and others},
  journal={arXiv:2403.12031},
  year={2024}
}
""",
        encoding="utf-8",
    )
    (p1 / "method.tex").write_text(
        r"""
We compare against RouterBench~\cite{hu2024routerbench} and report MT-Bench routing results in Table~\ref{tab:main}.
As illustrated in Figure~\ref{fig:pareto}, matrix factorization routing reaches 90\% of GPT-4 quality using only 35\% strong-model calls.
""",
        encoding="utf-8",
    )
    (p1 / "main.tex").write_text(
        r"""
\documentclass{article}
\title{RouteLLM: Learning to Route LLMs with Preference Data}
\begin{document}
\begin{abstract}
We train preference-based LLM routers to trade off quality and inference cost.
\end{abstract}
\section{Experiments}
\input{method}
\begin{table}[t]
\caption{Routing accuracy on RouterBench and MT-Bench.}
\label{tab:main}
\begin{tabular}{lcc}
\toprule
Method & RouterBench & MTBench \\
\midrule
Random & 62.4 & 71.0 \\
MatrixFactor & \textbf{84.2} & 88.5 \\
\bottomrule
\end{tabular}
\end{table}
\begin{figure}[t]
\includegraphics{figs/pareto}
\caption{Cost-quality Pareto curve on RouterBench.}
\label{fig:pareto}
\end{figure}
\begin{equation}
\label{eq:winprob}
P(y_w \succ y_l \mid x) = \sigma(s(x, M_w) - s(x, M_l))
\end{equation}
We formulate win probability in Eq.~\ref{eq:winprob}.
\end{document}
""",
        encoding="utf-8",
    )

    (p2 / "main.tex").write_text(
        r"""
\documentclass{article}
\title{RouterBench: A Benchmark for Multi-LLM Routing System}
\begin{document}
\begin{abstract}
RouterBench evaluates cost-aware multi-LLM routing across diverse reasoning tasks.
\end{abstract}
\section{Benchmark Results}
Table~\ref{tab:rb_main} summarizes baseline router performance, and Figure~\ref{fig:rb_curve} plots PGR across cost budgets.
\begin{table}[t]
\caption{RouterBench summary metrics across baselines.}
\label{tab:rb_main}
\begin{tabular}{lcc}
\toprule
Router & AvgScore & AvgCost \\
\midrule
Oracle & 89.1 & 0.42 \\
kNNRouter & 79.4 & 0.28 \\
\bottomrule
\end{tabular}
\end{table}
\begin{figure}[t]
\includegraphics{figs/routerbench_curve}
\caption{PGR vs normalized cost on RouterBench.}
\label{fig:rb_curve}
\end{figure}
\end{document}
""",
        encoding="utf-8",
    )

    papers = [
        (
            "2406.18665",
            p1,
            PaperMeta(
                paper_id="2406.18665",
                title="RouteLLM: Learning to Route LLMs with Preference Data",
                authors=["Isaac Ong", "Amjad Almahairi"],
                year=2024,
                arxiv_id="2406.18665",
            ),
        ),
        (
            "2403.12031",
            p2,
            PaperMeta(
                paper_id="2403.12031",
                title="RouterBench: A Benchmark for Multi-LLM Routing System",
                authors=["Qitian Jason Hu", "Jacob Bieker"],
                year=2024,
                arxiv_id="2403.12031",
            ),
        ),
    ]
    return LatexGraphBuilder(min_chars=40, max_chars=800), papers


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg_ours = RewardConfig.from_yaml(repo_root / "configs" / "reward_ours.yaml")
    cfg_b4 = RewardConfig.from_yaml(repo_root / "configs" / "reward_b4_uniform.yaml")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        builder, papers = _create_synthetic_corpus(tmp_path / "papers")
        graph = builder.build_corpus(papers)
        print("Graph stats:", graph.stats())

        mock_vlm = MockVLMClient(
            responses={
                "pareto": "MatrixFactor dominates the Pareto frontier at 35% strong-model calls with 90% GPT-4 quality.",
                "routerbench_curve": "PGR reaches 0.78 at normalized cost 0.30 before saturating.",
            }
        )
        cached_vlm = DiskCachedVLMClient(mock_vlm, cache_path=tmp_path / "vlm_cache.jsonl")
        suite = GraphToolSuite(graph=graph, vlm_client=cached_vlm)
        env = SciGraphEnv(suite, max_steps=8)

        # 1. Multi-hop trajectory demonstrating all 5 tools across both papers
        query = "Compare MatrixFactor RouterBench accuracy against Random and inspect the cross-paper Pareto curve."
        env.reset(query)
        s1 = env.step("search_nodes", {"query": "MatrixFactor RouterBench accuracy"})
        s2 = env.step("jump_ref", {"node_id": "2406.18665::p:1", "direction": "both"})
        s3 = env.step(
            "query_table_python",
            {
                "table_node_id": "2406.18665::tab:main",
                "python_code": "gain = round(float(df.loc[df['Method']=='MatrixFactor', 'RouterBench'].iloc[0] - df.loc[df['Method']=='Random', 'RouterBench'].iloc[0]), 1)\nresult = gain\nprint(result)",
            },
        )
        s4 = env.step("expand_graph", {"node_id": "2406.18665::tab:main", "relation": "benchmark"})
        s5 = env.step("inspect_figure_vlm", {"figure_node_id": "2406.18665::fig:pareto", "question": "What quality at 35% cost?"})
        assert all(r.ok for r in (s1, s2, s3, s4, s5)), "Expected all smoke demo tool calls to succeed"

        optimal_fig_traj = env.finalize(
            answer="MatrixFactor outperforms Random by 21.8 points (84.2 vs 62.4) on RouterBench and achieves 90% GPT-4 quality at 35% cost.",
            cited_nodes=["2406.18665::tab:main", "2406.18665::fig:pareto", "2403.12031::tab:rb_main", "2406.18665::fake_unvisited"],
        )

        # 2. Verify B1, B2, B3 baseline pipelines cleanly offline
        b1 = FlatTextRAGBaseline(
            graph=graph,
            chat_fn=lambda msgs, tools: {"content": "<answer>84.2</answer><citations>[\"2406.18665::p:1\"]</citations>"},
        ).run(query)
        b2 = StaticMultimodalLateFusionBaseline(
            graph=graph,
            chat_fn=lambda msgs, tools: {"content": "<answer>21.8</answer><citations>[\"2406.18665::tab:main\"]</citations>"},
            vlm_client=cached_vlm,
        ).run(query)

        turn = {"i": 0}
        def _react_mock(msgs, tools):
            turn["i"] += 1
            if turn["i"] == 1:
                return {"tool_calls": [{"id": "1", "function": {"name": "search_nodes", "arguments": '{"query": "MatrixFactor"}'}}]}
            return {"content": "<answer>21.8</answer><citations>[\"2406.18665::tab:main\"]</citations>"}

        b3 = PromptReActGraphAgent(env=SciGraphEnv(suite), chat_fn=_react_mock).run(query)
        print(
            f"Baselines ran: B1 cost={b1.total_cost:.2f}, B2 cost={b2.total_cost:.2f} (vlm={b2.vlm_calls}), "
            f"B3 cost={b3.total_cost:.2f}"
        )

        # 3. Verify 5 canonical trajectory scenarios under Ours vs B4
        gold_ans = "21.8"
        gold_nodes = {"2406.18665::tab:main", "2403.12031::tab:rb_main"}

        lazy = TrajectoryRecord(query=query, final_answer="0.0", cited_nodes=[], format_valid=True)
        memorized = TrajectoryRecord(query=query, final_answer="21.8", cited_nodes=[], format_valid=True)

        brute = TrajectoryRecord(query=query, final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        brute.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, list(gold_nodes)))
        for idx in range(2, 5):
            brute.record_step(StepRecord(idx, "inspect_figure_vlm", {}, "", True, 1.00, ["2406.18665::fig:pareto"]))

        opt_fig = TrajectoryRecord(query=query, final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        opt_fig.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, ["2406.18665::tab:main"]))
        opt_fig.record_step(StepRecord(2, "expand_graph", {}, "", True, 0.05, ["2403.12031::tab:rb_main"]))
        opt_fig.record_step(StepRecord(3, "inspect_figure_vlm", {}, "", True, 1.00, ["2406.18665::fig:pareto"]))

        opt_tab = TrajectoryRecord(query=query, final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        opt_tab.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, ["2406.18665::tab:main"]))
        opt_tab.record_step(StepRecord(2, "expand_graph", {}, "", True, 0.05, ["2403.12031::tab:rb_main"]))
        opt_tab.record_step(StepRecord(3, "query_table_python", {}, "", True, 0.10, ["2406.18665::tab:main"]))

        scenarios = [
            ("Lazy (0 tools, wrong)", lazy),
            ("Memorized (0 tools, right)", memorized),
            ("Brute-Force VLM (3 VLM)", brute),
            ("Optimal Figure (1 VLM)", opt_fig),
            ("Optimal Table (0 VLM)", opt_tab),
        ]
        print("\n=== Reward Ordering (Ours vs B4 Uniform) ===")
        ours_scores = []
        for label, tr in scenarios:
            ro = compute_trajectory_reward(tr, gold_ans, gold_nodes, config=cfg_ours, answer_type="numeric")
            rb = compute_trajectory_reward(tr, gold_ans, gold_nodes, config=cfg_b4, answer_type="numeric")
            ours_scores.append(ro.total)
            print(f"{label:28s} | Ours={ro.total:.4f} (ans={ro.r_ans}, evid={ro.r_evid:.3f}, cost={ro.r_cost:.3f}) | B4={rb.total:.4f}")

        assert ours_scores[0] < ours_scores[1] < ours_scores[2] < ours_scores[3] < ours_scores[4], (
            f"Unexpected Ours reward ordering: {ours_scores}"
        )

        # 4. Synthesize verified survey & BibTeX (verifying fake_unvisited is filtered out)
        survey = SurveySynthesizer(graph).synthesize(
            topic="Cost-Aware LLM Routing",
            sections=[("Accuracy vs. Cost Pareto Analysis", optimal_fig_traj)],
        )
        print("\n=== Synthesized Survey ===")
        print(survey.markdown)
        print("Warnings:", survey.hallucination_warnings)
        print("Evidence cards:", len(survey.evidence_cards))
        print("\n=== BibTeX ===\n" + survey.bibtex)
        assert len(survey.hallucination_warnings) == 1


if __name__ == "__main__":
    main()
