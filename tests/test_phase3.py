"""Phase 3 P0 security, isolation, tool recovery and matched-control regressions."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import subprocess
import sys
from collections import Counter
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
import pandas as pd
import yaml

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.env.table_sandbox import run_table_python, validate_table_code, UnsafeCodeError
from scigraph_rl.env.tools import GraphToolSuite, ToolResult
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, MockVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward
from scigraph_rl.rl.verl_reward_bridge import compute_score
from scigraph_rl.rl.verl_tools import SearchNodesTool, TrajectoryStore, sign_tool_trace
from scripts.build_sciroute_qa import (
    _extract_clean_table_entries, _generate_split_items, _is_clean_label,
    _to_verl_dataframe, build_train_subgraph, frozen_paper_split, has_renderable_image,
    related_figures, generate_dual_visual_items,
)
from scripts.generate_sft_trajectories import _argmax_python, _synthesize_one, exploration_candidates

ROOT = Path(__file__).resolve().parents[1]
GRID = [["Method", "Score"], ["Alpha", "10"], ["Beta", "20"], ["Gamma", "15"]]


def fixture() -> SciHeteroGraph:
    graph = SciHeteroGraph()
    for pid in ("train", "peer", "test"):
        graph.add_paper_meta(PaperMeta(pid, title=f"LLM {pid} paper"))
        graph.add_node(GraphNode(f"{pid}::paper", NodeType.PAPER, pid, title=f"LLM {pid} paper"))
        graph.add_node(GraphNode(f"{pid}::p", NodeType.PARAGRAPH, pid, text=f"{pid} has useful experimental evidence for scores and routing."))
        graph.add_node(GraphNode(f"{pid}::tab", NodeType.TABLE, pid, title="Scores", text="Alpha 10 Beta 20 Gamma 15",
                                 metadata={"caption": "Routing scores", "parsed_grid": GRID}))
        graph.add_edge(GraphEdge(f"{pid}::p", f"{pid}::tab", EdgeType.REFERS_TO))
    graph.add_node(GraphNode("hub::scores", NodeType.BENCHMARK, "GLOBAL", "Scores", "test-only hub text",
                             {"peers": ["test::tab"]}))
    for pid in ("train", "peer", "test"):
        graph.add_edge(GraphEdge(f"{pid}::tab", "hub::scores", EdgeType.EVALUATES_ON))
    graph.add_edge(GraphEdge("train::p", "test::paper", EdgeType.CITES, {"cite_key": "heldout2026"}))
    graph.add_node(GraphNode("train::fig", NodeType.FIGURE, "train", metadata={"caption": "Routing scores"}))
    return graph


def table_row(sample_id: str = "sample", category: str = "L1_table_argmax") -> dict:
    question = "In 'LLM train paper' (train), which Method achieves the highest Score? Return the exact entry name."
    return {"extra_info": {"sample_id": sample_id, "category": category, "query": question},
            "reward_model": {"ground_truth": {"answer": "Beta", "gold_nodes": ["train::tab"], "answer_type": "exact"}}}


class TestTableSandboxPhase3(unittest.TestCase):
    def test_single_namespace_lambda_and_comprehension(self):
        code = "bad = {'Alpha'}\nsub = df[df['Method'].apply(lambda s: s not in bad)]\nresult = [s for s in sub['Method'] if s not in bad]"
        out = run_table_python(GRID, code)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["result"], ["Beta", "Gamma"])

    def test_pandas_io_and_expensive_operations_blocked(self):
        for code in ("df.to_csv('x')", "df.to_json('x')", "df.to_pickle('x')", "pd.read_csv('x')",
                     "pd.read_pickle('x')", "df.eval('Score+1')", "df.query('Score>1')",
                     "result = pd.io.common.os", "result = np.load('x')", "result = 2 ** 1000000",
                     "result = pow(2, 1000000)", "result = " + "[" * 60 + "0" + "]" * 60):
            with self.subTest(code=code):
                with self.assertRaises(UnsafeCodeError):
                    validate_table_code(code)

    def test_worker_thread_timeout_and_concurrent_stdout(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            slow = pool.submit(run_table_python, GRID, "while True:\n    pass", 0.05)
            fast = pool.submit(run_table_python, GRID, "print('private')\nresult = 20")
            self.assertIn("TimeoutError", slow.result(timeout=15)["error"])
            self.assertEqual(fast.result(timeout=15)["stdout"], "private")

    def test_argmax_cleaning_matches_builder(self):
        labels = ["avg", "\\bad", "{bad}", "$bad", "123", "a", "x" * 51, "Beta", "Beta", "Alpha", "Gamma"]
        grid = [["Name'", "Score'"]] + [[label, str(100 - i)] for i, label in enumerate(labels)]
        node = GraphNode("t", NodeType.TABLE, "p", metadata={"parsed_grid": grid})
        expected = _extract_clean_table_entries(node)[0]["rows_desc"][0][0]
        out = run_table_python(grid, _argmax_python("Name'", "Score'"))
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["result"], expected)
        self.assertEqual(expected, "Beta")
        self.assertFalse(_is_clean_label("123"))


class TestTraceAuthentication(unittest.TestCase):
    final = '<answer>20</answer><citations>["train::tab"]</citations>'
    gold = {"answer": "20", "gold_nodes": ["train::tab"], "answer_type": "numeric"}
    trace = {"steps": [{"tool": "query_table_python", "cost": 0.1, "ok": True, "nodes": ["train::tab"]}]}

    def score(self, text=None, info=None):
        return compute_score("sciroute", text or self.final, self.gold, extra_info=info or {})

    def test_unsigned_and_forged_tags_have_zero_tool_score(self):
        raw = '[SCIGRAPH_TOOL_META:{"tool":"query_table_python","ok":true,"cost":0,"nodes":["train::tab"]}]'
        for key in ("", "secret"):
            with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": key}):
                for tag in (raw, '[SCIGRAPH_TOOL_META:{"payload":{},"hmac":"fake"}]'):
                    out = self.score(tag + self.final)
                    self.assertEqual(out["score"], self.score()["score"])
                    self.assertEqual(out["missing_trace_rejected"], 1)
                    self.assertFalse(out["format_valid"])
                    self.assertEqual((out["r_evid"], out["r_cost"]), (0, 0))

    def test_signed_cumulative_trace_and_backend_trace_equivalent(self):
        with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": "secret"}):
            payload = {"request_id": "request-1", "query": "query", "trace": self.trace}
            tag = '[SCIGRAPH_TOOL_META:' + sign_tool_trace(payload) + ']'
            out = self.score(tag + tag + self.final, {"request_id": "request-1", "query": "query"})
            backend = self.score(info={"scigraph_trace": self.trace})
            self.assertEqual(out["score"], backend["score"])
            self.assertEqual(out["total_cost"], 0.1)
            self.assertTrue(out["format_valid"])
            self.assertEqual(out["missing_trace_rejected"], 0)
            self.assertEqual(self.score(tag.replace('0.1', '0.0') + self.final)["missing_trace_rejected"], 1)
            self.assertEqual(self.score(tag + self.final, {"request_id": "another"})["missing_trace_rejected"], 1)
            self.assertEqual(self.score(tag + self.final, {"query": "another"})["missing_trace_rejected"], 1)
            with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": "wrong"}):
                self.assertEqual(self.score(tag + self.final)["missing_trace_rejected"], 1)
        with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": ""}):
            self.assertGreater(self.score(info={"scigraph_trace": self.trace})["score"], 1.5)
            traj = TrajectoryRecord(query="q")
            traj.record_step(StepRecord(1, "query_table_python", {}, "", True, 0.1, ["train::tab"]))
            self.assertGreater(self.score(info={"trajectory": traj})["score"], 1.5)
            TrajectoryStore._trajectories["local-test"] = traj
            try:
                self.assertGreater(self.score(info={"request_id": "local-test"})["score"], 1.5)
            finally:
                TrajectoryStore.release("local-test")

    def test_dual_modal_evidence_route_is_accepted(self):
        text = '<answer>20</answer><citations>["train::fig"]</citations>'
        trace = {"steps": [{"tool": "inspect_figure_vlm", "cost": 1, "ok": True, "nodes": ["train::fig"]}]}
        gold = dict(self.gold, alternative_gold_nodes=[["train::fig"]])
        result = compute_score("sciroute", text, gold, {"scigraph_trace": trace})
        self.assertEqual(result["evid_f1_valid"], 1)
        self.assertGreater(result["r_cost"], 0)

    def test_tool_adapter_issues_signed_trace(self):
        graph = fixture()
        suite = GraphToolSuite(graph)
        async def run():
            tool = SearchNodesTool(tool_suite=suite)
            agent = SimpleNamespace(request_id="tool-request", extra_fields={})
            iid, _ = await tool.create()
            try:
                response, _, _ = await tool.execute(iid, {"query": "Scores"}, agent_data=agent)
                return response.text, agent.extra_fields
            finally:
                await tool.release(iid)
                TrajectoryStore.release("tool-request")
        with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": "secret"}):
            text, fields = asyncio.run(run())
            signed = self.score(text + self.final)
            trusted = self.score(info=fields)
            self.assertEqual(signed["score"], trusted["score"])
        with patch.dict(os.environ, {"SCIGRAPH_TRACE_HMAC_KEY": ""}):
            text, _ = asyncio.run(run())
            self.assertNotIn("[SCIGRAPH_TOOL_META:", text)


class TestTrainingIsolation(unittest.TestCase):
    def test_induced_graph_and_hub_observations_have_no_heldout_content(self):
        graph = build_train_subgraph(fixture(), {"train", "peer"}, {"test"})
        serialized = json.dumps(graph.to_dict())
        for secret in ("test::", "LLM test paper", "test-only hub text", "heldout2026"):
            self.assertNotIn(secret, serialized)
        suite = GraphToolSuite(graph)
        for idx in range(140):
            if idx % 3 == 0:
                result = suite.search_nodes("Scores", top_k=50)
            elif idx % 3 == 1:
                result = suite.jump_ref("train::p")
            else:
                result = suite.expand_graph("train::tab")
            self.assertTrue(result.ok)
            self.assertNotIn("test::", result.observation)
            for nid in result.accessed_nodes:
                self.assertIn(graph.get_node(nid).paper_id, {"train", "peer", "GLOBAL"})
        with self.assertRaises(ValueError):
            build_train_subgraph(fixture(), {"test"}, {"test"})

    def test_real_frozen_split_read_only(self):
        graph = SciHeteroGraph.load_json(ROOT / "data/processed/sciroute_graph.json")
        frozen = ROOT / "data/processed/sciroute_test.jsonl"
        digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
        train, test = frozen_paper_split(graph, frozen)
        self.assertEqual((len(train), len(test), len(train & test)), (28, 9, 0))
        induced = build_train_subgraph(graph, train, test)
        self.assertEqual({p.paper_id for p in induced.list_papers()}, train)
        suite = GraphToolSuite(induced)
        anchors = list(induced.iter_nodes())
        for idx in range(140):
            anchor = anchors[idx % len(anchors)]
            if idx % 3 == 0:
                out = suite.search_nodes(("LLM", "routing", "benchmark", "accuracy", "retrieval")[idx % 5], top_k=15)
            elif idx % 3 == 1:
                out = suite.jump_ref(anchor.node_id)
            else:
                out = suite.expand_graph(anchor.node_id)
            self.assertFalse({induced.get_node(n).paper_id for n in out.accessed_nodes} & test)
            self.assertFalse(any(pid in out.observation for pid in test))
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), digest)

    def test_freeze_export_expanded_l2_and_independent_dual_eval(self):
        frozen_names = ["sciroute_test.jsonl", "sciroute_graph.json", "ood_m3sciqa_test.jsonl", "ood_m3sciqa_graph.json",
                        "ood_paperscope_test.jsonl", "ood_paperscope_graph.json"]
        digests = {name: hashlib.sha256((ROOT / "data/processed" / name).read_bytes()).hexdigest() for name in frozen_names}
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            out = Path(tmp)
            command = [sys.executable, str(ROOT / "scripts/build_sciroute_qa.py"), "--freeze-test",
                       "--graph-path", str(ROOT / "data/processed/sciroute_graph.json"),
                       "--frozen-test-path", str(ROOT / "data/processed/sciroute_test.jsonl"),
                       "--out-dir", tmp, "--dual-visual-out", str(out / "sciroute_test_dual_visual.jsonl")]
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            train_df = pd.read_parquet(out / "sciroute_train.parquet")
            train_graph = SciHeteroGraph.load_json(out / "sciroute_train_graph.json")
            train_pids = {p.paper_id for p in train_graph.list_papers()}
            self.assertEqual(len(train_pids), 28)
            categories = Counter(r["extra_info"]["category"] for r in train_df.to_dict("records"))
            ratio = sum(v for k, v in categories.items() if k.startswith("L2_")) / len(train_df)
            self.assertGreaterEqual(ratio, 0.20)
            self.assertLessEqual(ratio, 0.25)
            self.assertGreater(categories["L1_dual_modal"], 0)
            rows = train_df.to_dict("records")
            hidden = sum(bool(r["extra_info"]["task_metadata"].get("open_retrieval")) for r in rows)
            self.assertGreater(hidden / len(rows), 0.30)
            self.assertLess(hidden / len(rows), 0.40)
            for row in rows:
                info = row["extra_info"]
                self.assertTrue(set(info["task_metadata"]["paper_ids"]) <= train_pids)
                if info["category"] == "L2_citation_hop":
                    target_pid = list(row["reward_model"]["ground_truth"]["gold_nodes"])[-1].split("::")[0]
                    self.assertNotIn(target_pid, info["query"])
            auxiliary = [json.loads(line) for line in (out / "sciroute_test_dual_visual.jsonl").read_text().splitlines()]
            self.assertGreaterEqual(len(auxiliary), 20)
            self.assertLessEqual(len(auxiliary), 25)
            test_pids = {p for line in (ROOT / "data/processed/sciroute_test.jsonl").read_text().splitlines() for p in json.loads(line)["paper_ids"]}
            self.assertTrue(all(set(x["paper_ids"]) <= test_pids for x in auxiliary))
            self.assertTrue(all(not str(x["answer"]).startswith(tuple(test_pids)) for x in auxiliary))
            self.assertTrue(all(x["alternative_gold_nodes"] == [[x["figure_node_id"]]] for x in auxiliary))
            # Exercise the actual serialized nested parquet schema for all L2 forms.
            representatives = {}
            for row in rows:
                meta = row["extra_info"]["task_metadata"]
                key = (row["extra_info"]["category"], meta.get("operation"))
                if key[0].startswith("L2_"):
                    representatives.setdefault(key, row)
            for key, row in representatives.items():
                with self.subTest(task=key):
                    record = _synthesize_one(train_graph, GraphToolSuite(train_graph), row, RewardConfig())
                    self.assertIsNotNone(record)
                    self.assertEqual(record["reward_breakdown"]["r_ans"], 1)
        for name, digest in digests.items():
            self.assertEqual(hashlib.sha256((ROOT / "data/processed" / name).read_bytes()).hexdigest(), digest)


class TestToolRecoveryAndControls(unittest.TestCase):
    def test_empty_search_and_table_error_preview(self):
        suite = GraphToolSuite(fixture())
        empty = suite.execute("search_nodes", {"query": "Scores", "paper_id": "missing", "node_types": ["TABLE"]})
        self.assertEqual(empty.meta["num_hits"], 0)
        self.assertIn("without paper_id", empty.observation)
        self.assertIn("node_types", empty.observation)
        found = suite.search_nodes("Scores", paper_id="train", node_types=["TABLE"])
        self.assertIn("columns=['Method', 'Score']", found.observation)
        self.assertIn("first 2 rows", found.observation)
        bad = suite.query_table_python("train::tab", "result = df['missing']")
        self.assertFalse(bad.ok)
        for text in ("columns=", "dtypes=", "df.head(3)", "Gamma"):
            self.assertIn(text, bad.observation)

    def test_network_errors_structured_and_not_cached(self):
        graph = fixture()
        for exc in (requests.Timeout("timeout"), requests.ConnectionError("unreachable"), TimeoutError("deadline")):
            client = MockVLMClient(handler=lambda *args: (_ for _ in ()).throw(exc))
            out = GraphToolSuite(graph, vlm_client=client).execute("inspect_figure_vlm", {"figure_node_id": "train::fig", "question": "q"})
            self.assertFalse(out.ok)
            with patch("scigraph_rl.env.vlm_client._encode_image_data_url", return_value="data:image/png;base64,AA"), patch("requests.post", side_effect=exc):
                remote = OpenAICompatibleVLMClient()
                self.assertFalse(remote.inspect_figure(["image.png"], "caption", "q")["ok"])
                with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
                    cached = DiskCachedVLMClient(remote, Path(tmp) / "cache.jsonl")
                    self.assertFalse(cached.inspect_figure(["image.png"], "caption", "q")["ok"])
                    self.assertFalse(cached.cache_path.exists())

    def test_b4_matched_only_changes_tool_costs(self):
        load = lambda name: yaml.safe_load((ROOT / "configs" / name).read_text())
        self.assertEqual(load("reward_b4_matched.yaml"), load("reward_ours.yaml"))
        gamma = load("reward_ours_gamma15.yaml")
        gamma["gamma"] = 0.5
        self.assertEqual(gamma, load("reward_ours.yaml"))
        ours, matched = load("env_config.yaml"), load("env_config_b4_uniform.yaml")
        self.assertEqual(set(matched.pop("tool_costs").values()), {0.25})
        ours.pop("tool_costs")
        self.assertEqual(ours, matched)
        a, b = load("verl_grpo_tools_sciroute_train.yaml"), load("verl_grpo_tools_sciroute_train_b4_matched.yaml")
        for ta, tb in zip(a["tools"], b["tools"]):
            self.assertTrue(ta["config"]["graph_path"].endswith("sciroute_train_graph.json"))
            self.assertTrue(tb["config"]["env_config_path"].endswith("env_config_b4_uniform.yaml"))
            tb["config"]["env_config_path"] = ta["config"]["env_config_path"]
        self.assertEqual(a, b)
        cfg = RewardConfig.from_yaml(ROOT / "configs/reward_b4_matched.yaml")
        rewards = []
        for tool in ("query_table_python", "inspect_figure_vlm"):
            traj = TrajectoryRecord(query="q", final_answer="20", cited_nodes=["train::tab"], format_valid=True)
            traj.record_step(StepRecord(1, tool, {}, "", True, 0.25, ["train::tab"]))
            rewards.append(compute_trajectory_reward(traj, "20", ["train::tab"], cfg, "numeric"))
        self.assertEqual(rewards[0].total, rewards[1].total)
        self.assertGreater(rewards[0].r_evid, 0)
        self.assertGreater(rewards[0].r_cost, 0)


class TestSFTGradientAccumulation(unittest.TestCase):
    def test_tail_batch_uses_actual_count(self):
        from scripts.train_sft_coldstart import normalize_accumulated_gradients
        class Gradient:
            def __init__(self, value):
                self.value = value
            def div_(self, divisor):
                self.value /= divisor
        # The same per-sample gradient gives the same optimizer input for a full
        # four-sample window and a two-sample tail; untrained parameters are skipped.
        for count in (4, 2, 1):
            grad = Gradient(3.0 * count)
            normalize_accumulated_gradients([SimpleNamespace(grad=grad), SimpleNamespace(grad=None)], count)
            self.assertEqual(grad.value, 3.0)
        with self.assertRaises(ValueError):
            normalize_accumulated_gradients([], 0)


class TestOODMetrics(unittest.TestCase):
    def test_reference_only_and_joint_retrieval(self):
        from scigraph_rl.benchmarks.m3sciqa_loader import BenchmarkSample, evaluate_m3sciqa_retrieval
        sample = BenchmarkSample("q", "m3sciqa", "multi", "q", "a", gold_papers=["anchor", "reference"], anchor_paper="anchor")
        anchor = evaluate_m3sciqa_retrieval([["anchor"]], [sample])
        self.assertEqual(anchor["mrr"], 1)
        self.assertEqual(anchor["reference_only_mrr"], 0)
        self.assertEqual(anchor["joint_paper_recall"], 0)
        both = evaluate_m3sciqa_retrieval([["anchor", "reference"]], [sample])
        self.assertEqual(both["reference_only_mrr"], 0.5)
        self.assertEqual(both["joint_paper_recall"], 1)
        self.assertEqual(both["joint_paper_recall@1"], 0)
        self.assertEqual(both["joint_paper_recall@3"], 1)

    def test_paperscope_retrieval_mrr(self):
        from scigraph_rl.benchmarks.m3sciqa_loader import BenchmarkSample
        from scigraph_rl.benchmarks.paperscope_loader import evaluate_paperscope
        sample = BenchmarkSample("q", "paperscope", "retrieval", "q", "a", gold_papers=["ref"])
        result = evaluate_paperscope(["a"], [["other", "ref"]], [sample])
        self.assertEqual(result["mrr"], 0.5)
        self.assertEqual(result["paper_recall"], 1)


class TestSFTAdmission(unittest.TestCase):
    def test_failed_and_wrong_table_results_rejected(self):
        graph = fixture()
        for ok, value in ((False, "Beta"), (True, "Alpha"), (True, None)):
            suite = GraphToolSuite(graph)
            execute = suite.execute
            def fake(name, arguments):
                if name == "query_table_python":
                    return ToolResult(ok, name, "fake", ["train::tab"], 0.1, {"result": value})
                return execute(name, arguments)
            with patch.object(suite, "execute", side_effect=fake):
                self.assertIsNone(_synthesize_one(graph, suite, table_row(), RewardConfig()))
        record = _synthesize_one(graph, GraphToolSuite(graph), table_row(), RewardConfig())
        self.assertIsNotNone(record)
        self.assertEqual(record["reward_breakdown"]["r_ans"], 1)
        self.assertEqual(record["reward_breakdown"]["vlm_calls"], 0)

    def test_exploratory_uses_related_real_figure_clean_has_none(self):
        graph = fixture()
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            img = Path(tmp) / "fig.png"
            img.write_bytes(b"image")
            fig = graph.get_node("train::fig")
            fig.metadata["image_paths"] = [str(img)]
            graph.add_edge(GraphEdge("train::p", "train::fig", EdgeType.REFERS_TO))
            fig.metadata["caption"] = "Unrelated architecture"
            self.assertEqual(related_figures(graph, graph.get_node("train::tab"), "Score"), [])
            fig.metadata["caption"] = "Routing Score"
            self.assertTrue(related_figures(graph, graph.get_node("train::tab"), "Score"))
            sample_id = next(str(n) for n in range(100) if int(hashlib.sha256(("explore:" + str(n)).encode()).hexdigest()[:8], 16) / 2**32 < 0.35)
            row = table_row(sample_id)
            clean = _synthesize_one(graph, GraphToolSuite(graph), row, RewardConfig(), "clean")
            exploratory = _synthesize_one(graph, GraphToolSuite(graph), row, RewardConfig(), "exploratory")
            self.assertIsNotNone(clean)
            self.assertIsNotNone(exploratory)
            self.assertEqual(clean["reward_breakdown"]["vlm_calls"], 0)
            self.assertEqual(exploratory["reward_breakdown"]["vlm_calls"], 1)

    def test_open_search_deterministic_and_dual_metadata_survives(self):
        graph = fixture()
        sample_id = next(str(n) for n in range(100) if int(hashlib.sha256(str(n).encode()).hexdigest()[:8], 16) / 2**32 < 0.4)
        rec = _synthesize_one(graph, GraphToolSuite(graph), table_row(sample_id, "L1_dual_modal"), RewardConfig())
        self.assertIsNotNone(rec)
        searches = [m["tool_calls"][0]["function"]["arguments"] for m in rec["messages"]
                    if m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "search_nodes"]
        self.assertTrue(searches)
        self.assertTrue(all("paper_id" not in args for args in searches))

    def test_cross_environment_image_path_resolution(self):
        graph = fixture()
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            img = Path(tmp) / "fig.png"
            eps = Path(tmp) / "fig.eps"
            img.write_bytes(b"image")
            eps.write_bytes(b"eps")
            rel = img.relative_to(ROOT).as_posix()
            eps_rel = eps.relative_to(ROOT).as_posix()
            fig = graph.get_node("train::fig")
            fig.metadata["caption"] = "Routing Score"
            graph.add_edge(GraphEdge("train::p", "train::fig", EdgeType.REFERS_TO))
            for prefix in ("/workspace", "/home/metax/agent"):
                mapped = f"{prefix}/{rel}"
                fig.metadata["image_paths"] = [mapped]
                self.assertTrue(has_renderable_image([mapped]))
                self.assertTrue(related_figures(graph, graph.get_node("train::tab"), "Score"))
                self.assertIn("train::fig", exploration_candidates(graph, ["train::tab"]))
                self.assertFalse(has_renderable_image([f"{prefix}/{eps_rel}"]))


class TestModuleDSurvey(unittest.TestCase):
    def test_observations_linked_and_merged_without_changing_existing_fields(self):
        from scigraph_rl.survey.synthesizer import SurveySynthesizer
        graph = fixture()
        first = TrajectoryRecord(query="first", cited_nodes=["train::tab", "train::fig", "test::tab", "missing::node"])
        first.record_step(StepRecord(1, "search_nodes", {}, "search preview", True, 0.05, ["train::tab", "train::fig"]))
        second = TrajectoryRecord(query="second", cited_nodes=["train::tab", "train::fig"])
        second.record_step(StepRecord(1, "query_table_python", {"table_node_id": "train::tab", "python_code": "result = 20"},
                                     'result: {"Method": "Beta", "Score": 20}', True, 0.1, ["train::tab"]))
        # A referenced argument links an observation even if an adapter omits accessed_nodes.
        second.record_step(StepRecord(2, "inspect_figure_vlm", {"figure_node_id": "train::fig"},
                                     "The blue curve reaches 35%.", True, 1, []))
        second.visited_nodes.add("train::fig")
        second.record_step(StepRecord(3, "query_table_python", {"table_node_id": "train::tab"},
                                     "Error: result 999", False, 0.1, ["train::tab"]))
        out = SurveySynthesizer(graph).synthesize("Routing", [("first", first), ("second", second)])
        self.assertEqual(len(out.hallucination_warnings), 2)
        self.assertEqual(len(out.evidence_cards), 2)
        cards = {c["node_id"]: c for c in out.evidence_cards}
        self.assertIn("markdown", cards["train::tab"])
        self.assertIn("image_paths", cards["train::fig"])
        for card in cards.values():
            self.assertTrue({"node_id", "node_type", "paper_id", "title", "caption", "mentions", "observations"} <= card.keys())
        table_obs = cards["train::tab"]["observations"]
        self.assertTrue(any('"Score": 20' in o["observation"] and o["tool_name"] == "query_table_python" for o in table_obs))
        self.assertTrue(any(not o["ok"] for o in table_obs))
        figure_obs = cards["train::fig"]["observations"]
        self.assertTrue(any("35%" in o["observation"] for o in figure_obs))
        self.assertFalse(any(o["tool_name"] == "query_table_python" for o in figure_obs))
        self.assertEqual(SurveySynthesizer(graph)._build_card(graph.get_node("train::p"))["observations"], [])

    def test_claim_verifier_grounding_units_context_and_unvisited_citations(self):
        from scigraph_rl.survey.synthesizer import SurveySynthesizer, verify_survey_claims
        graph = fixture()
        trajectory = TrajectoryRecord(query="q", cited_nodes=["train::tab", "train::fig"])
        trajectory.record_step(StepRecord(1, "query_table_python", {"table_node_id": "train::tab", "python_code": "result = 999"},
                                         'result: [{"Method": "Alpha", "Score": 10}, {"Method": "Beta", "Score": 20}]', True, 0.1, ["train::tab"]))
        trajectory.record_step(StepRecord(2, "inspect_figure_vlm", {"figure_node_id": "train::fig"},
                                         "The blue curve reaches 35%.", True, 1, ["train::fig"]))
        trajectory.record_step(StepRecord(3, "query_table_python", {}, "Beta scores 777", False, 0.1, ["train::tab"]))
        trajectory.record_step(StepRecord(4, "search_nodes", {}, "Beta scores 888", True, 0.05, ["train::tab"]))
        cards = SurveySynthesizer(graph).synthesize("q", [("q", trajectory)]).evidence_cards
        for claim in ("Beta achieves a Score of 20 [train::tab].", "Alpha scores 10.0 [train::tab].",
                      "The blue curve reaches 35% [train::fig].",
                      "| Method: Beta; Score: 20 | [train::tab] |"):
            self.assertTrue(verify_survey_claims(claim, cards)["passed"], claim)
        for claim, reason in (("Beta scores 999 [train::tab].", "ungrounded_number"),
                              ("Beta scores 777 [train::tab].", "ungrounded_number"),
                              ("Beta scores 888 [train::tab].", "ungrounded_number"),
                              ("Alpha scores 20 [train::tab].", "ungrounded_numeric_context"),
                              ("The blue curve reaches 35 [train::fig].", "ungrounded_number"),
                              ("Beta scores 20 [test::tab].", "unknown_citation"),
                              ("Beta scores 20 [made-up].", "unknown_citation"),
                              ("# Title [unvisited::node]", "unknown_citation"),
                              ("| Source [unvisited::node] |\n| :--- |", "unknown_citation"),
                              ("Beta scores 20.", "missing_citation"),
                              ("Beta never scores 20 [train::tab].", "comparison_requires_explicit_support")):
            result = verify_survey_claims(claim, cards)
            self.assertFalse(result["passed"], claim)
            self.assertIn(reason, result["diagnostics"][0]["errors"])
        self.assertFalse(verify_survey_claims("# Empty survey", cards)["passed"])

    def test_all_nine_papers_offline_two_stage_real_graph(self):
        from scripts.run_survey_demo import TEST_PAPER_IDS, SUBTOPIC_QUERIES, main
        expected = {"2304.12244", "2402.07314", "2402.18571", "2410.12096", "2503.09516",
                    "2504.20595", "2506.09033", "2608.14575", "2608.25992"}
        self.assertEqual(set(TEST_PAPER_IDS), expected)
        self.assertTrue(all(any(pid in query for _, query in SUBTOPIC_QUERIES) for pid in expected))
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            # Fail immediately if the offline path accidentally contacts any endpoint.
            with patch("requests.post", side_effect=AssertionError("offline network call")):
                status = main(["--dry-run", "--out-dir", tmp])
            self.assertEqual(status, 0)
            payload = json.loads((Path(tmp) / "demo_evidence_cards.json").read_text())
            self.assertTrue(payload["stage1"]["passed"])
            self.assertEqual(set(payload["stage1"]["covered_papers"]), expected)
            self.assertEqual(payload["stage2"]["mode"], "deterministic_local")
            self.assertTrue(payload["claim_verification"]["passed"])
            self.assertGreater(payload["claim_verification"]["quantitative_claims"], 0)
            self.assertEqual(payload["hallucination_warnings"], [])
            self.assertTrue(any(o["tool_name"] == "query_table_python" and o["ok"]
                                for c in payload["evidence_cards"] for o in c["observations"]))
            self.assertEqual(len(payload["section_traces"]), 9)
            for name in ("demo_survey.md", "demo_survey.bib", "demo_verification.json"):
                self.assertTrue((Path(tmp) / name).read_text())

    def test_local_endpoint_stage2_defaults_overrides_and_failure_enforcement(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import re
        import threading
        from scripts.run_survey_demo import TEST_PAPER_IDS, grounded_fallback, main
        graph = SciHeteroGraph()
        for pid in TEST_PAPER_IDS:
            graph.add_paper_meta(PaperMeta(pid, title="Routing experiments"))
            graph.add_node(GraphNode(f"{pid}::tab", NodeType.TABLE, pid, title="Routing scores",
                                     metadata={"parsed_grid": GRID}))
        requests_seen = []
        state = {"bad": False, "warn": False}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests_seen.append((self.path, payload))
                if "tools" in payload:
                    query = payload["messages"][1]["content"]
                    pid = re.search(r"\d{4}\.\d{4,5}", query)[0]
                    if not any(m["role"] == "tool" for m in payload["messages"]):
                        message = {"role": "assistant", "tool_calls": [{"id": "table", "type": "function", "function": {
                            "name": "query_table_python", "arguments": json.dumps({"table_node_id": f"{pid}::tab",
                            "python_code": "result = df.head(3).to_dict(orient='records')"})}}]}
                    else:
                        ids = [f"{pid}::tab"] + (["unvisited::table"] if state["warn"] else [])
                        message = {"role": "assistant", "content": '<answer>Beta scores 20</answer><citations>' + json.dumps(ids) + '</citations>'}
                else:
                    cards = json.loads(payload["messages"][1]["content"])["evidence_cards"]
                    content = grounded_fallback(cards)
                    if state["bad"]:
                        content += "Beta scores 999 [" + cards[0]["node_id"] + "].\n"
                    message = {"role": "assistant", "content": content}
                data = json.dumps({"choices": [{"message": message}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            folder = Path(tmp)
            graph_path = folder / "graph.json"
            graph.save_json(graph_path)
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            common = ["--graph-path", str(graph_path), "--base-url", url + "/policy/v1", "--model", "ours-policy",
                      "--out-dir", str(folder), "--max-turns", "3"]
            try:
                self.assertEqual(main(common), 0)
                self.assertEqual(requests_seen[-1][0], "/policy/v1/chat/completions")
                self.assertEqual(requests_seen[-1][1]["model"], "ours-policy")
                writer_payload = requests_seen[-1][1]
                self.assertNotIn("tools", writer_payload)
                self.assertEqual(set(json.loads(writer_payload["messages"][1]["content"])), {"evidence_cards"})
                self.assertEqual(main(common + ["--stage2-base-url", url + "/writer/v1", "--stage2-model", "writer"]), 0)
                self.assertEqual(requests_seen[-1][0], "/writer/v1/chat/completions")
                self.assertEqual(requests_seen[-1][1]["model"], "writer")
                self.assertEqual(main(common + ["--stage2-local-fallback"]), 0)
                self.assertIn("tools", requests_seen[-1][1])
                state["bad"] = True
                self.assertEqual(main(common), 1)
                result = json.loads((folder / "demo_verification.json").read_text())
                self.assertFalse(result["claim_verification"]["passed"])
                self.assertGreater(result["claim_verification"]["failed_claims"], 0)
                state.update(bad=False, warn=True)
                self.assertEqual(main(common), 1)
                result = json.loads((folder / "demo_evidence_cards.json").read_text())
                self.assertFalse(result["stage1"]["passed"])
                self.assertTrue(result["hallucination_warnings"])
                self.assertIn("tools", requests_seen[-1][1])  # Stage 2 was gated.
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class TestModuleDResults(unittest.TestCase):
    def test_summary_clustered_pairs_all_methods_partial_files_and_training(self):
        from scripts.plot_results import (METHOD_LABELS, _canonical_method, _load_eval_results,
                                         _parse_verl_log, _parse_rollout_vlm_curve, generate_report, _bootstrap)
        from scripts.run_survey_demo import TEST_PAPER_IDS
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            folder = Path(tmp)
            data = folder / "data"
            data.mkdir()
            items = [{"sample_id": f"q{i}", "paper_ids": [pid]} for i, pid in enumerate(TEST_PAPER_IDS)]
            for name in ("sciroute_test.jsonl", "sciroute_test_dual_visual.jsonl"):
                (data / name).write_text("\n".join(json.dumps(x) for x in items))
            for method in list(METHOD_LABELS) + ["ours_grpo_clean", "b4_matched_clean", "custom-label"]:
                canonical = _canonical_method(method)
                predictions = [{"sample_id": x["sample_id"], "acc": 1.0 if canonical.startswith("ours_") else 0.0,
                                "evid_f1": 1.0, "total_cost": 0.2, "vlm_calls": 0.0} for x in items]
                summary = {"accuracy": predictions[0]["acc"], "num_samples": 9, "avg_cost": 0.2,
                           "avg_vlm_calls": 0, "evid_f1": 1.0}
                payload = {"method": "ours_grpo" if method == "custom-label" else canonical, "phase": 3,
                           "datasets": {name: {"summary": summary, "predictions": predictions}
                                        for name in ("sciroute", "sciroute_dual_visual")}}
                payload["datasets"]["m3sciqa"] = {"summary": {"reference_only_mrr": 0.5, "joint_paper_recall": 0.7}}
                payload["datasets"]["paperscope"] = {"summary": {"paper_recall": 0.6, "mrr": 0.5}}
                (folder / f"eval_{method}.json").write_text(json.dumps(payload))
            (folder / "eval_historical.json").write_text(json.dumps({"method": "b5_sft", "phase": 2,
                "datasets": {"sciroute": {"summary": {"accuracy": 0.4}}}}))
            (folder / "eval_partial.json").write_text('{"datasets":')
            (folder / "logs").mkdir()
            (folder / "logs/ours_clean.log").write_text(
                "step:1 - critic/score/mean:1.2 - critic/rewards/mean:1.2\n"
                "step:36 - critic/score/mean:1.7e+0 - acc:0.8 - vlm_calls:0.1\n"
                "step:37 - critic/score/mean:2.0\n")
            log = _parse_verl_log(folder / "logs/ours_clean.log")
            self.assertEqual([r["step"] for r in log], [1, 36])
            self.assertNotIn("acc_mean", log[0])
            rollout = folder / "rollouts_grpo_ours_clean"
            rollout.mkdir()
            (rollout / "36.jsonl").write_text(json.dumps({"score": 1.9, "acc": 0.9, "vlm_calls": 0.2}) + '\n{"incomplete":')
            self.assertEqual(_parse_rollout_vlm_curve(rollout)[0]["acc_mean"], 0.9)
            self.assertEqual(len(_load_eval_results(folder)), len(METHOD_LABELS) + 4)
            self.assertEqual(_canonical_method("ours_grpo_clean"), "ours_grpo")
            self.assertEqual(_canonical_method("custom-label", {"method": "ours_grpo"}), "ours_grpo")
            report = generate_report(folder, data).read_text()
            for text in ("SciRoute-MMBench (N=69", "sciroute_dual_visual", "9/9", "95% CI", "reference_only_mrr",
                         "joint_paper_recall", "Restricted-index / anchor-scope", "Phase 2 (historical)",
                         "Phase 3 (updated-tool re-run)", "ours_grpo_clean vs b4_matched_clean", "ours_grpo vs b5_sft",
                         "1.000 [1.000, 1.000]", "CI unavailable", "N/A"):
                self.assertIn(text, report)
            self.assertNotIn("ours_grpo vs historical", report)
            self.assertIn("36", (folder / "training_curves.svg").read_text())
            self.assertIn("GRPO Accuracy", (folder / "training_curves.svg").read_text())
            for name in ("pareto_frontier", "pareto_frontier_dual_visual", "training_curves"):
                for extension in ("svg", "png"):
                    self.assertGreater((folder / f"{name}.{extension}").stat().st_size, 0)
            # Perfect within-paper dependence must not be bootstrapped as independent questions.
            rows = [{"cluster": p, "acc": value} for p, value in (("a", 0), ("b", 1)) for _ in range(20)]
            ci = _bootstrap(rows, "acc")
            self.assertEqual((ci["mean"], ci["low"], ci["high"], ci["clusters"]), (0.5, 0, 1, 2))

    def test_empty_results_directory_generates_incremental_report(self):
        from scripts.plot_results import generate_report
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            folder = Path(tmp)
            text = generate_report(folder, folder / "missing").read_text()
            self.assertIn("No evaluation artifacts", text)
            self.assertIn("No training logs/rollouts", text)
            self.assertTrue((folder / "training_curves.png").exists())


if __name__ == "__main__":
    unittest.main()
