"""Anti-hacking 4-term gated reward function for cost-asymmetric multi-hop graph RL."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from scigraph_rl.env.graph_env import TrajectoryRecord

from .answer_verifier import verify_answer


@dataclass
class RewardConfig:
    """Configuration controlling Ours vs. B4 (Uniform-Cost) reward behavior."""

    mode: str = "ours"  # "ours" or "b4_uniform"
    w_ans: float = 1.0
    w_evid: float = 0.5
    w_cost: float = 0.4
    gamma: float = 0.5
    fmt_penalty: float = -0.2
    unvisited_citation_penalty: float = 0.2
    ans_gate_threshold: float = 0.8
    recall_gate_threshold: float = 0.5
    uniform_step_penalty: float = 0.02

    @classmethod
    def from_yaml(cls, path: str | Path) -> RewardConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class RewardBreakdown:
    """Detailed reward breakdown for logging, diagnostics, and ablation plots."""

    total: float
    r_fmt: float
    r_ans: float
    r_evid: float
    r_cost: float
    evid_recall_visited: float
    evid_f1_valid: float
    unvisited_ratio: float
    total_cost: float
    vlm_calls: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _recall(pred_set: set[str], gold_set: set[str]) -> float:
    if not gold_set:
        return 1.0 if not pred_set else 0.0
    return len(pred_set & gold_set) / len(gold_set)


def _f1(pred_set: set[str], gold_set: set[str]) -> float:
    if not gold_set and not pred_set:
        return 1.0
    if not gold_set or not pred_set:
        return 0.0
    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0
    prec = tp / len(pred_set)
    rec = tp / len(gold_set)
    return 2.0 * prec * rec / (prec + rec)


def parse_final_response(text: str) -> tuple[str, list[str], bool]:
    """Extract the final <answer>...</answer> and <citations>[...]</citations> from model output."""
    ans_matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    cit_matches = re.findall(r"<citations>\s*(.*?)\s*</citations>", text, flags=re.DOTALL | re.IGNORECASE)
    if not ans_matches:
        return text.strip(), [], False

    answer = ans_matches[-1].strip()
    if not cit_matches:
        return answer, [], False

    raw_cits = cit_matches[-1].strip()
    citations: list[str] = []
    if not raw_cits:
        return answer, [], True

    def _clean_cit(token: Any) -> str:
        t = str(token).strip().strip("[]\"'` ")
        if " | " in t:
            t = t.split(" | ", 1)[0].strip()
        return t

    if raw_cits.startswith("["):
        try:
            parsed = json.loads(raw_cits)
            if isinstance(parsed, list):
                flat: list[str] = []
                for x in parsed:
                    if isinstance(x, list):
                        flat.extend(_clean_cit(y) for y in x)
                    else:
                        flat.append(_clean_cit(x))
                citations = [c for c in flat if c]
                return answer, citations, True
        except json.JSONDecodeError:
            pass

    citations = [_clean_cit(c) for c in re.split(r"[,;\n]+", raw_cits)]
    citations = [c for c in citations if c]
    return answer, citations, True


def compute_trajectory_reward(
    traj: TrajectoryRecord,
    gold_answer: Any,
    gold_nodes: set[str] | list[str],
    config: RewardConfig | None = None,
    answer_type: str = "auto",
) -> RewardBreakdown:
    """Compute the 4-term gated trajectory reward (or B4 uniform-step baseline)."""
    cfg = config or RewardConfig()
    gold_set = {str(n).strip() for n in gold_nodes if str(n).strip()}
    declared_set = {str(n).strip() for n in traj.cited_nodes if str(n).strip()}

    r_fmt = 0.0 if (traj.format_valid and not traj.malformed_loop) else float(cfg.fmt_penalty)
    r_ans = float(verify_answer(traj.final_answer, gold_answer, answer_type=answer_type))

    e_valid = declared_set & traj.visited_nodes
    unvisited_cited = declared_set - traj.visited_nodes
    unvisited_ratio = len(unvisited_cited) / max(len(declared_set), 1)

    evid_recall_visited = _recall(traj.visited_nodes, gold_set)
    evid_recall_valid = _recall(e_valid, gold_set)
    evid_f1_valid = _f1(e_valid, gold_set)

    if cfg.mode == "b4_uniform":
        r_evid = 0.0
        r_cost = -float(cfg.uniform_step_penalty) * float(len(traj.steps))
        total = r_fmt + cfg.w_ans * r_ans + r_cost
        return RewardBreakdown(
            total=round(total, 6),
            r_fmt=round(r_fmt, 6),
            r_ans=round(r_ans, 6),
            r_evid=0.0,
            r_cost=round(r_cost, 6),
            evid_recall_visited=round(evid_recall_visited, 6),
            evid_f1_valid=round(evid_f1_valid, 6),
            unvisited_ratio=round(unvisited_ratio, 6),
            total_cost=round(traj.total_cost, 6),
            vlm_calls=traj.vlm_calls,
        )

    r_evid = (
        0.3 * evid_recall_visited
        + 0.7 * evid_f1_valid
        - float(cfg.unvisited_citation_penalty) * unvisited_ratio
    )

    gate_open = (r_ans >= cfg.ans_gate_threshold) and (
        not gold_set or evid_recall_valid >= cfg.recall_gate_threshold
    )
    r_cost = math.exp(-cfg.gamma * traj.total_cost) if gate_open else 0.0

    total = r_fmt + cfg.w_ans * r_ans + cfg.w_evid * r_evid + cfg.w_cost * r_cost
    return RewardBreakdown(
        total=round(total, 6),
        r_fmt=round(r_fmt, 6),
        r_ans=round(r_ans, 6),
        r_evid=round(r_evid, 6),
        r_cost=round(r_cost, 6),
        evid_recall_visited=round(evid_recall_visited, 6),
        evid_f1_valid=round(evid_f1_valid, 6),
        unvisited_ratio=round(unvisited_ratio, 6),
        total_cost=round(traj.total_cost, 6),
        vlm_calls=traj.vlm_calls,
    )
