"""veRL custom reward bridge (compute_score) with Ray cross-process trajectory reconstruction."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.reward.reward_fn import RewardConfig, compute_trajectory_reward, parse_final_response
from scigraph_rl.rl.verl_tools import TrajectoryStore


_TOOL_META_RE = re.compile(r"\[SCIGRAPH_TOOL_META:(\{.*?\})\]")


def _trajectory_from_trace_dict(trace: dict[str, Any], query: str = "") -> TrajectoryRecord:
    traj = TrajectoryRecord(query=query)
    steps = trace.get("steps") or []
    if steps:
        for idx, s in enumerate(steps, start=1):
            traj.record_step(
                StepRecord(
                    step_idx=idx,
                    tool_name=str(s.get("tool", "unknown")),
                    arguments={},
                    observation="",
                    ok=bool(s.get("ok", True)),
                    cost=float(s.get("cost", 0.0)),
                    accessed_nodes=[str(n) for n in (s.get("nodes") or [])],
                )
            )
    else:
        traj.visited_nodes = {str(n) for n in (trace.get("visited_nodes") or [])}
        traj.total_cost = float(trace.get("total_cost", 0.0))
        traj.vlm_calls = int(trace.get("vlm_calls", 0))
        traj.table_calls = int(trace.get("table_calls", 0))
        traj.graph_calls = int(trace.get("graph_calls", 0))
        traj.invalid_calls = int(trace.get("invalid_calls", 0))
    traj.malformed_loop = bool(trace.get("malformed_loop", False))
    return traj


def _trajectory_from_solution_str(solution_str: str, query: str = "") -> TrajectoryRecord:
    traj = TrajectoryRecord(query=query)
    for idx, raw_json in enumerate(_TOOL_META_RE.findall(solution_str), start=1):
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        traj.record_step(
            StepRecord(
                step_idx=idx,
                tool_name=str(payload.get("tool", "unknown")),
                arguments={},
                observation="",
                ok=bool(payload.get("ok", True)),
                cost=float(payload.get("cost", 0.0)),
                accessed_nodes=[str(n) for n in (payload.get("nodes") or [])],
            )
        )
    return traj


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """veRL reward manager entrypoint returning total score and breakdown metrics."""
    info = dict(extra_info or {})
    query = str(info.get("query", ""))

    traj: TrajectoryRecord | None = None
    if isinstance(info.get("scigraph_trace"), dict):
        traj = _trajectory_from_trace_dict(info["scigraph_trace"], query=query)
    if traj is None:
        traj_key = info.get("instance_id") or info.get("request_id")
        if traj_key:
            traj = TrajectoryStore.get_trajectory(str(traj_key))
    if traj is None and isinstance(info.get("trajectory"), TrajectoryRecord):
        traj = info["trajectory"]
    if traj is None:
        traj = _trajectory_from_solution_str(solution_str, query=query)

    answer, cited_nodes, format_valid = parse_final_response(solution_str)
    traj.final_answer = answer
    traj.cited_nodes = cited_nodes
    traj.format_valid = format_valid and not traj.malformed_loop

    reward_cfg_path = os.environ.get("SCIGRAPH_REWARD_CONFIG") or info.get("reward_config_path")
    if reward_cfg_path:
        cfg = RewardConfig.from_yaml(reward_cfg_path)
    elif isinstance(info.get("reward_config"), RewardConfig):
        cfg = info["reward_config"]
    else:
        cfg = RewardConfig(mode=str(info.get("reward_mode", "ours")))

    gt_dict = dict(ground_truth) if isinstance(ground_truth, dict) else {"answer": ground_truth}
    gold_answer = gt_dict.get("answer", "")
    raw_gold_nodes = gt_dict.get("gold_nodes", [])
    gold_nodes = [str(n) for n in list(raw_gold_nodes)] if raw_gold_nodes is not None else []
    answer_type = str(gt_dict.get("answer_type", "auto"))

    breakdown = compute_trajectory_reward(
        traj=traj,
        gold_answer=gold_answer,
        gold_nodes=gold_nodes,
        config=cfg,
        answer_type=answer_type,
    )
    return {
        "score": breakdown.total,
        "acc": breakdown.r_ans,
        **breakdown.to_dict(),
    }
