"""Deterministic answer verification and anti-hacking 4-term gated reward."""

from .answer_verifier import verify_answer
from .reward_fn import RewardBreakdown, RewardConfig, compute_trajectory_reward, parse_final_response

__all__ = [
    "RewardBreakdown",
    "RewardConfig",
    "compute_trajectory_reward",
    "parse_final_response",
    "verify_answer",
]
