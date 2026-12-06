"""veRL custom reward bridge (compute_score) with Ray cross-process trajectory reconstruction."""

from __future__ import annotations

import json
import hashlib
import hmac
from copy import deepcopy
from dataclasses import replace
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


_TOOL_META_RE = re.compile(r"\[SCIGRAPH_TOOL_META:")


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


def _trajectory_from_solution_str(
    solution_str: str, query: str = "", request_id: str | None = None,
) -> TrajectoryRecord | None:
    """Verify tool-issued cumulative traces; unsigned/model-authored tags carry no trust."""
    key = os.environ.get("SCIGRAPH_TRACE_HMAC_KEY")
    if not key:
        return None
    accepted: list[dict[str, Any]] = []
    for marker in _TOOL_META_RE.finditer(solution_str):
        try:
            # raw_decode respects nested arrays/objects and literal brackets in strings.
            envelope, end = json.JSONDecoder().raw_decode(solution_str[marker.end():marker.end() + 1000000])
            if solution_str[marker.end() + end:marker.end() + end + 1] != "]":
                continue
            if not isinstance(envelope, dict):
                continue
            payload = envelope["payload"]
            canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            expected = hmac.new(key.encode(), canonical.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, str(envelope.get("hmac", ""))):
                continue
            if request_id is not None and payload.get("request_id") != request_id:
                continue
            if payload.get("query") and query and payload["query"] != query:
                continue
            if not isinstance(payload.get("trace"), dict):
                continue
            accepted.append(payload)
        except (ValueError, KeyError, TypeError):
            continue
    if not accepted:
        return None
    # Refuse to combine steps from different requests, even when each tag is signed.
    if len({p.get("request_id") for p in accepted}) != 1:
        return None
    latest = max(accepted, key=lambda p: len(p["trace"].get("steps", [])))
    return _trajectory_from_trace_dict(latest["trace"], query=query)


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
        traj_key = info.get("request_id") or info.get("instance_id")
        if traj_key:
            traj = TrajectoryStore.get_trajectory(str(traj_key))
    if traj is None and isinstance(info.get("trajectory"), TrajectoryRecord):
        traj = info["trajectory"]
    if traj is None:
        traj = _trajectory_from_solution_str(
            solution_str, query=query, request_id=str(info["request_id"]) if info.get("request_id") else None,
        )
    missing_trace = traj is None
    traj = deepcopy(traj) if traj is not None else TrajectoryRecord(query=query)

    answer, cited_nodes, format_valid = parse_final_response(solution_str)
    traj.final_answer = answer
    traj.cited_nodes = cited_nodes
    traj.format_valid = format_valid and not traj.malformed_loop and not missing_trace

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
    # Dual-modal tasks accept either complete evidence route. Alternative sets are
    # trusted ground-truth data; the model cannot add its own evidence alternatives.
    raw_alternatives = gt_dict.get("alternative_gold_nodes")
    alternatives = list(raw_alternatives) if raw_alternatives is not None else []
    if alternatives:
        candidates = [gold_nodes] + [[str(n) for n in group] for group in alternatives]
        valid_cited = set(traj.cited_nodes) & traj.visited_nodes
        gold_nodes = max(candidates, key=lambda group: len(valid_cited & set(group)) / max(len(set(group)), 1))

    if missing_trace:
        cfg = replace(cfg, w_evid=0.0, w_cost=0.0)

    breakdown = compute_trajectory_reward(
        traj=traj,
        gold_answer=gold_answer,
        gold_nodes=gold_nodes,
        config=cfg,
        answer_type=answer_type,
    )
    if missing_trace:
        breakdown.r_evid = 0.0
        breakdown.r_cost = 0.0
    return {
        "missing_trace_rejected": int(missing_trace),
        "missing_trace_count": int(missing_trace),
        "format_valid": traj.format_valid,
        "score": breakdown.total,
        "acc": breakdown.r_ans,
        **breakdown.to_dict(),
    }
