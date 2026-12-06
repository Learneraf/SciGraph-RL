"""Stateful MDP environment tracking authoritative visited nodes, costs, and trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .tools import GraphToolSuite, ToolResult


@dataclass
class StepRecord:
    """Single MDP interaction step."""

    step_idx: int
    tool_name: str
    arguments: dict[str, Any]
    observation: str
    ok: bool
    cost: float
    accessed_nodes: list[str] = field(default_factory=list)


@dataclass
class TrajectoryRecord:
    """Complete rollout trajectory with authoritative backend evidence & cost counters."""

    query: str
    steps: list[StepRecord] = field(default_factory=list)
    visited_nodes: set[str] = field(default_factory=set)
    total_cost: float = 0.0
    vlm_calls: int = 0
    table_calls: int = 0
    graph_calls: int = 0
    invalid_calls: int = 0
    consecutive_invalid_calls: int = 0
    malformed_loop: bool = False
    final_answer: str = ""
    cited_nodes: list[str] = field(default_factory=list)
    format_valid: bool = True

    # Appended to preserve positional compatibility of the v1 dataclass.
    visited_nodes_ordered: list[str] = field(default_factory=list)
    latency_sec: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    vlm_latency_sec: float = 0.0
    token_usage_complete: bool = True

    def record_step(self, step: StepRecord) -> None:
        self.steps.append(step)
        self.total_cost = round(self.total_cost + step.cost, 6)
        if step.ok:
            for node_id in step.accessed_nodes:
                if node_id not in self.visited_nodes:
                    self.visited_nodes_ordered.append(node_id)
                self.visited_nodes.add(node_id)
            self.consecutive_invalid_calls = 0
        else:
            self.invalid_calls += 1
            self.consecutive_invalid_calls += 1

        if step.tool_name == "inspect_figure_vlm":
            self.vlm_calls += 1
        elif step.tool_name == "query_table_python":
            self.table_calls += 1
        elif step.tool_name in ("search_nodes", "jump_ref", "expand_graph"):
            self.graph_calls += 1


class SciGraphEnv:
    """Multi-turn MDP environment wrapping GraphToolSuite with step limits and anti-cheat tracking."""

    def __init__(
        self,
        tool_suite: GraphToolSuite,
        max_steps: int = 8,
        max_consecutive_invalid_calls: int = 2,
    ) -> None:
        self.tool_suite = tool_suite
        self.max_steps = max_steps
        self.max_consecutive_invalid_calls = max_consecutive_invalid_calls
        self._traj: TrajectoryRecord | None = None
        self._last_call_sig: str | None = None

    def reset(self, query: str) -> TrajectoryRecord:
        """Start a fresh trajectory for `query`."""
        self._traj = TrajectoryRecord(query=query)
        self._last_call_sig = None
        return self._traj

    @property
    def trajectory(self) -> TrajectoryRecord:
        if self._traj is None:
            raise RuntimeError("Environment must be reset() before calling step() or finalize().")
        return self._traj

    def step(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute one tool action and update authoritative trajectory state."""
        traj = self.trajectory
        if len(traj.steps) >= self.max_steps:
            traj.malformed_loop = True
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                observation=f"Max step budget ({self.max_steps}) reached. Output final <answer> and <citations> now.",
                cost=0.0,
                meta={"error": "max_steps_exceeded"},
            )

        sig = f"{tool_name}:{sorted(arguments.items()) if isinstance(arguments, dict) else arguments}"
        is_repeat = sig == self._last_call_sig
        self._last_call_sig = sig

        result = self.tool_suite.execute(tool_name, arguments)
        if is_repeat and not result.ok:
            traj.malformed_loop = True

        step_rec = StepRecord(
            step_idx=len(traj.steps) + 1,
            tool_name=tool_name,
            arguments=dict(arguments),
            observation=result.observation,
            ok=result.ok,
            cost=result.cost,
            accessed_nodes=list(result.accessed_nodes),
        )
        traj.record_step(step_rec)
        if traj.consecutive_invalid_calls >= self.max_consecutive_invalid_calls:
            traj.malformed_loop = True
        return result

    def finalize(self, answer: str, cited_nodes: list[str], format_valid: bool = True) -> TrajectoryRecord:
        """Attach final answer and declared citations to the trajectory."""
        traj = self.trajectory
        traj.final_answer = answer.strip()
        traj.cited_nodes = [c.strip() for c in cited_nodes if str(c).strip()]
        traj.format_valid = bool(format_valid) and not traj.malformed_loop
        return traj
