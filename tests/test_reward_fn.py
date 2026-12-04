"""Unit tests for answer_verifier and anti-hacking 4-term gated reward."""

from __future__ import annotations

import unittest
from pathlib import Path

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.reward.answer_verifier import verify_answer
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward, parse_final_response


class TestRewardFn(unittest.TestCase):
    def test_answer_verifier_modes(self) -> None:
        self.assertEqual(verify_answer("84.2%", "84.2", answer_type="numeric"), 1.0)
        self.assertEqual(verify_answer("0.842", "84.2%", answer_type="numeric"), 1.0)
        self.assertEqual(verify_answer("The gain is 21.8.", 21.8, answer_type="numeric"), 1.0)
        self.assertEqual(verify_answer("10.0", 21.8, answer_type="numeric"), 0.0)

        self.assertEqual(verify_answer("MatrixFactor", "matrixfactor", answer_type="exact"), 1.0)
        self.assertAlmostEqual(verify_answer(["RouteLLM", "HybridLLM"], ["RouteLLM", "GraphRouter"], answer_type="set"), 0.5)
        self.assertGreater(verify_answer("RouteLLM improves routing cost", "RouteLLM lowers routing cost", answer_type="token_f1"), 0.5)

    def test_parse_final_response(self) -> None:
        ans, cits, ok = parse_final_response('<think>done</think><answer>21.8</answer><citations>["p1::tab:1", "p2::fig:2"]</citations>')
        self.assertTrue(ok)
        self.assertEqual(ans, "21.8")
        self.assertEqual(cits, ["p1::tab:1", "p2::fig:2"])

        _, _, ok_missing = parse_final_response("21.8 without tags")
        self.assertFalse(ok_missing)

    def test_five_scenario_ordering_and_gates(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cfg_ours = RewardConfig.from_yaml(repo_root / "configs" / "reward_ours.yaml")
        cfg_b4 = RewardConfig.from_yaml(repo_root / "configs" / "reward_b4_uniform.yaml")

        gold_ans = "21.8"
        gold_nodes = {"p1::tab:1", "p2::tab:2"}

        lazy = TrajectoryRecord(query="q", final_answer="0.0", cited_nodes=[], format_valid=True)
        memorized = TrajectoryRecord(query="q", final_answer="21.8", cited_nodes=[], format_valid=True)

        brute = TrajectoryRecord(query="q", final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        brute.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, list(gold_nodes)))
        for idx in range(2, 5):
            brute.record_step(StepRecord(idx, "inspect_figure_vlm", {}, "", True, 1.00, ["p1::fig:1"]))

        opt_fig = TrajectoryRecord(query="q", final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        opt_fig.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, ["p1::tab:1"]))
        opt_fig.record_step(StepRecord(2, "expand_graph", {}, "", True, 0.05, ["p2::tab:2"]))
        opt_fig.record_step(StepRecord(3, "inspect_figure_vlm", {}, "", True, 1.00, ["p1::fig:1"]))

        opt_tab = TrajectoryRecord(query="q", final_answer="21.8", cited_nodes=list(gold_nodes), format_valid=True)
        opt_tab.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, ["p1::tab:1"]))
        opt_tab.record_step(StepRecord(2, "expand_graph", {}, "", True, 0.05, ["p2::tab:2"]))
        opt_tab.record_step(StepRecord(3, "query_table_python", {}, "", True, 0.10, ["p1::tab:1"]))

        r_lazy = compute_trajectory_reward(lazy, gold_ans, gold_nodes, cfg_ours, answer_type="numeric")
        r_mem = compute_trajectory_reward(memorized, gold_ans, gold_nodes, cfg_ours, answer_type="numeric")
        r_brute = compute_trajectory_reward(brute, gold_ans, gold_nodes, cfg_ours, answer_type="numeric")
        r_fig = compute_trajectory_reward(opt_fig, gold_ans, gold_nodes, cfg_ours, answer_type="numeric")
        r_tab = compute_trajectory_reward(opt_tab, gold_ans, gold_nodes, cfg_ours, answer_type="numeric")

        # Cost gate closed for lazy and memorized
        self.assertEqual(r_lazy.r_cost, 0.0)
        self.assertEqual(r_mem.r_cost, 0.0)

        # Strict ordering across all 5 canonical cases
        self.assertLess(r_lazy.total, r_mem.total)
        self.assertLess(r_mem.total, r_brute.total)
        self.assertLess(r_brute.total, r_fig.total)
        self.assertLess(r_fig.total, r_tab.total)

        # Unvisited citation hacking gets penalized
        hack = TrajectoryRecord(query="q", final_answer="21.8", cited_nodes=["p1::tab:1", "p1::fake_node"], format_valid=True)
        hack.record_step(StepRecord(1, "search_nodes", {}, "", True, 0.05, ["p1::tab:1"]))
        r_hack = compute_trajectory_reward(hack, gold_ans, {"p1::tab:1"}, cfg_ours, answer_type="numeric")
        self.assertGreater(r_hack.unvisited_ratio, 0.0)

        # B4 uniform treats 1 VLM call and 1 table call equally (both 3 steps => same penalty)
        b4_fig = compute_trajectory_reward(opt_fig, gold_ans, gold_nodes, cfg_b4, answer_type="numeric")
        b4_tab = compute_trajectory_reward(opt_tab, gold_ans, gold_nodes, cfg_b4, answer_type="numeric")
        self.assertEqual(b4_fig.total, b4_tab.total)


if __name__ == "__main__":
    unittest.main()
