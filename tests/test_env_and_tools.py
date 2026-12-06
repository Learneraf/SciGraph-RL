"""Unit tests for SciGraphEnv, table sandbox, VLM disk cache, veRL adapters, baselines, and synthesizer."""

from __future__ import annotations

import asyncio
import os
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from scigraph_rl.baselines.b1_text_rag import FlatTextRAGBaseline
from scigraph_rl.baselines.b2_late_fusion import StaticMultimodalLateFusionBaseline
from scigraph_rl.baselines.b3_react_agent import PromptReActGraphAgent
from scigraph_rl.env.graph_env import SciGraphEnv
from scigraph_rl.env.table_sandbox import run_table_python
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, MockVLMClient
from scigraph_rl.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.rl.verl_reward_bridge import compute_score
from scigraph_rl.rl.verl_tools import (
    InspectFigureVLMTool,
    QueryTablePythonTool,
    SearchNodesTool,
    TrajectoryStore,
)
from scigraph_rl.survey.synthesizer import SurveySynthesizer


def _build_fixture_graph(img_path: Path) -> SciHeteroGraph:
    img_path.write_bytes(b"FAKEPNG")
    g = SciHeteroGraph()
    g.add_paper_meta(
        PaperMeta(
            paper_id="p1",
            title="RouteLLM",
            authors=["Isaac Ong"],
            year=2024,
        )
    )
    g.add_paper_meta(PaperMeta(paper_id="p2", title="RouterBench", authors=["Qitian Hu"], year=2024))

    g.add_node(GraphNode("p1::paper", NodeType.PAPER, "p1", "RouteLLM", "Preference routing paper"))
    g.add_node(GraphNode("p2::paper", NodeType.PAPER, "p2", "RouterBench", "Routing benchmark"))
    g.add_node(GraphNode("p1::p:1", NodeType.PARAGRAPH, "p1", "Exp", "MatrixFactor achieves 84.2% accuracy in Table 1."))
    g.add_node(
        GraphNode(
            "p1::tab:1",
            NodeType.TABLE,
            "p1",
            "Table 1",
            "RouterBench scores",
            metadata={
                "caption": "RouterBench accuracy",
                "markdown": "| Method | Score |\n| --- | --- |\n| Random | 62.4% |\n| MatrixFactor | 84.2% |",
                "parsed_grid": [["Method", "Score"], ["Random", "62.4%"], ["MatrixFactor", "84.2%"]],
            },
        )
    )
    g.add_node(
        GraphNode(
            "p1::fig:1",
            NodeType.FIGURE,
            "p1",
            "Figure 1",
            "Pareto frontier plot",
            metadata={"caption": "Pareto frontier", "image_paths": [str(img_path)]},
        )
    )
    g.add_node(GraphNode("bench::RouterBench", NodeType.BENCHMARK, "GLOBAL", "RouterBench", "Benchmark hub"))

    g.add_edge(GraphEdge("p1::p:1", "p1::tab:1", EdgeType.REFERS_TO, {"context_sentence": "See Table 1."}))
    g.add_edge(GraphEdge("p1::p:1", "p2::paper", EdgeType.CITES, {"cite_key": "hu2024"}))
    g.add_edge(GraphEdge("p1::tab:1", "bench::RouterBench", EdgeType.EVALUATES_ON))
    return g


class TestEnvAndTools(unittest.TestCase):
    def test_table_sandbox_safety_and_math(self) -> None:
        grid = [["Method", "Acc"], ["Random", "62.4%"], ["MatrixFactor", "84.2%"]]
        ok_res = run_table_python(
            grid,
            "result = round(float(df.loc[df['Method']=='MatrixFactor', 'Acc'].iloc[0] - df.loc[df['Method']=='Random', 'Acc'].iloc[0]), 1)",
        )
        self.assertTrue(ok_res["ok"])
        self.assertAlmostEqual(ok_res["result"], 21.8, places=4)

        for bad_code in (
            "import os\nresult = os.listdir('.')",
            "result = open('/etc/passwd').read()",
            "result = ().__class__.__bases__",
        ):
            bad_res = run_table_python(grid, bad_code)
            self.assertFalse(bad_res["ok"])
            self.assertIsNotNone(bad_res["error"])

    def test_disk_cached_vlm_client_persists_hits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "vlm_cache.jsonl"
            mock1 = MockVLMClient(responses={"Pareto": "90% quality at 35% cost."})
            cached1 = DiskCachedVLMClient(mock1, cache_file)
            out1 = cached1.inspect_figure([str(Path(tmp) / "fig.png")], "Pareto plot", "Quality at 35%?")
            out2 = cached1.inspect_figure([str(Path(tmp) / "fig.png")], "Pareto plot", "Quality at 35%?")
            self.assertEqual(out1, out2)
            self.assertEqual(cached1.api_calls, 1)
            self.assertEqual(cached1.cache_hits, 1)
            self.assertEqual(len(mock1.calls), 1)

            # Re-open from disk with a fresh MockVLMClient -> should hit disk cache without API call
            mock2 = MockVLMClient(responses={"Pareto": "SHOULD NOT BE CALLED"})
            cached2 = DiskCachedVLMClient(mock2, cache_file)
            out3 = cached2.inspect_figure([str(Path(tmp) / "fig.png")], "Pareto plot", "Quality at 35%?")
            self.assertEqual(out3, out1)
            self.assertEqual(len(mock2.calls), 0)

    def test_env_tools_verl_lifecycle_and_survey(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            g = _build_fixture_graph(tmp_path / "fig1.png")
            vlm = DiskCachedVLMClient(MockVLMClient(responses={"Pareto": "90% quality"}), tmp_path / "cache.jsonl")
            suite = GraphToolSuite(graph=g, vlm_client=vlm)
            env = SciGraphEnv(suite, max_steps=4)

            env.reset("What is MatrixFactor gain?")
            r1 = env.step("search_nodes", {"query": "MatrixFactor"})
            r2 = env.step("jump_ref", {"node_id": "p1::p:1"})
            r3 = env.step("query_table_python", {"table_node_id": "p1::tab:1", "python_code": "result = 21.8"})
            r4 = env.step("inspect_figure_vlm", {"figure_node_id": "p1::fig:1", "question": "Pareto trend?"})
            self.assertTrue(all(r.ok for r in (r1, r2, r3, r4)))
            self.assertEqual(env.trajectory.vlm_calls, 1)
            self.assertEqual(env.trajectory.table_calls, 1)
            self.assertEqual(env.trajectory.graph_calls, 2)
            self.assertAlmostEqual(env.trajectory.total_cost, 1.20, places=4)

            # Exceeding max_steps triggers malformed_loop
            r5 = env.step("search_nodes", {"query": "extra"})
            self.assertFalse(r5.ok)
            self.assertTrue(env.trajectory.malformed_loop)

            # Test veRL BaseTool lifecycle + compute_score bridge (direct instance_id)
            async def _run_verl() -> dict:
                search_tool = SearchNodesTool(tool_suite=suite)
                table_tool = QueryTablePythonTool(tool_suite=suite)
                fig_tool = InspectFigureVLMTool(tool_suite=suite)
                iid, _ = await search_tool.create(query="MatrixFactor gain")
                await search_tool.execute(iid, {"query": "MatrixFactor"})
                await table_tool.execute(iid, {"table_node_id": "p1::tab:1", "python_code": "result = 21.8"})
                await fig_tool.execute(iid, {"figure_node_id": "p1::fig:1", "question": "Pareto?"})
                score = compute_score(
                    data_source="sciroute",
                    solution_str='<answer>21.8</answer><citations>["p1::tab:1"]</citations>',
                    ground_truth={"answer": "21.8", "gold_nodes": ["p1::tab:1"], "answer_type": "numeric"},
                    extra_info={"instance_id": iid},
                )
                await search_tool.release(iid)
                self.assertIsNone(TrajectoryStore.get_trajectory(iid))
                return score

            verl_score = asyncio.run(_run_verl())
            self.assertEqual(verl_score["acc"], 1.0)
            self.assertGreater(verl_score["score"], 1.5)

            # Test ToolAgentLoop multi-turn AgentData lifecycle + Ray cross-process [SCIGRAPH_TOOL_META] fallback
            async def _run_tool_agent_loop_sim() -> tuple[dict, dict]:
                class _FakeAgentData:
                    def __init__(self, request_id: str) -> None:
                        self.request_id = request_id
                        self.extra_fields: dict = {}

                search_tool = SearchNodesTool(tool_suite=suite)
                table_tool = QueryTablePythonTool(tool_suite=suite)
                agent_data = _FakeAgentData(request_id="req_multiturn_001")

                iid1, _ = await search_tool.create()
                resp1, _, _ = await search_tool.execute(iid1, {"query": "MatrixFactor"}, agent_data=agent_data)
                await search_tool.release(iid1)

                iid2, _ = await table_tool.create()
                resp2, _, _ = await table_tool.execute(
                    iid2, {"table_node_id": "p1::tab:1", "python_code": "result = 21.8"}, agent_data=agent_data
                )
                await table_tool.release(iid2)

                self.assertIn("scigraph_trace", agent_data.extra_fields)
                self.assertIn("p1::tab:1", agent_data.extra_fields["scigraph_trace"]["visited_nodes"])

                # Cross-process fallback: no TrajectoryStore key, only solution_str containing tool responses
                transcript = f"{resp1.text}\n{resp2.text}\n<answer>21.8</answer><citations>[\"p1::tab:1\"]</citations>"
                score_from_text = compute_score(
                    data_source="sciroute",
                    solution_str=transcript,
                    ground_truth={"answer": "21.8", "gold_nodes": ["p1::tab:1"], "answer_type": "numeric"},
                    extra_info={},
                )
                score_from_trace = compute_score(
                    data_source="sciroute",
                    solution_str='<answer>21.8</answer><citations>["p1::tab:1"]</citations>',
                    ground_truth={"answer": "21.8", "gold_nodes": ["p1::tab:1"], "answer_type": "numeric"},
                    extra_info={"scigraph_trace": agent_data.extra_fields["scigraph_trace"]},
                )
                TrajectoryStore.release("req_multiturn_001")
                return score_from_text, score_from_trace

            with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": "unit-test-only-key"}):
                sc_text, sc_trace = asyncio.run(_run_tool_agent_loop_sim())
            self.assertEqual(sc_text["acc"], 1.0)
            self.assertGreater(sc_text["score"], 1.5)
            self.assertAlmostEqual(sc_text["score"], sc_trace["score"], places=5)

            # Test Baselines & SurveySynthesizer hallucination filter
            b1 = FlatTextRAGBaseline(g, lambda m, t: {"content": "<answer>84.2</answer><citations>[\"p1::p:1\"]</citations>"}).run("q")
            b2 = StaticMultimodalLateFusionBaseline(
                g,
                lambda m, t: {"content": "<answer>84.2</answer><citations>[\"p1::fig:1\"]</citations>"},
                vlm_client=vlm,
            ).run("q")
            self.assertEqual(b1.vlm_calls, 0)
            self.assertEqual(b2.vlm_calls, 1)

            b3 = PromptReActGraphAgent(
                env=SciGraphEnv(suite),
                chat_fn=lambda m, t: {"content": "<answer>84.2</answer><citations>[\"p1::tab:1\"]</citations>"},
            ).run("q")
            # p1::tab:1 was never visited by b3 so synthesizer must filter it with warning
            survey = SurveySynthesizer(g).synthesize("Routing", [("Section 1", b3)])
            self.assertEqual(len(survey.hallucination_warnings), 1)
            self.assertEqual(len(survey.evidence_cards), 0)


if __name__ == "__main__":
    unittest.main()
