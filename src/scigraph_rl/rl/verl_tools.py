"""veRL 0.8.0 BaseTool implementations wrapping GraphToolSuite for multi-turn GRPO rollouts."""

from __future__ import annotations

import json
import hashlib
import hmac
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, MockVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.store import SciHeteroGraph

try:  # Inside verl:0.8.0 Docker container
    from verl.tools.base_tool import BaseTool  # type: ignore
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse  # type: ignore

    HAS_VERL = True
except ImportError:  # Fallback shim on host / unit tests without verl installed
    HAS_VERL = False

    @dataclass
    class ToolResponse:  # type: ignore[no-redef]
        text: str | None = None
        image: list[Any] | None = None
        video: list[Any] | None = None

    class OpenAIFunctionToolSchema:  # type: ignore[no-redef]
        def __init__(self, type: str = "function", function: Any = None) -> None:
            self.type = type
            self.function = function

        @classmethod
        def model_validate(cls, data: dict[str, Any]) -> OpenAIFunctionToolSchema:
            fn_dict = data.get("function", {})

            class _Fn:
                def __init__(self, payload: dict[str, Any]) -> None:
                    self.name = payload["name"]
                    self.description = payload.get("description", "")
                    self.parameters = payload.get("parameters", {})
                    self.raw = payload

            return cls(type=data.get("type", "function"), function=_Fn(fn_dict))

        def model_dump(self, **kwargs: Any) -> dict[str, Any]:
            fn = self.function.raw if hasattr(self.function, "raw") else self.function
            return {"type": self.type, "function": fn}

    class BaseTool:  # type: ignore[no-redef]
        def __init__(self, config: dict[str, Any], tool_schema: OpenAIFunctionToolSchema) -> None:
            self.config = config
            self.tool_schema = tool_schema
            self.name = tool_schema.function.name

        def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
            return self.tool_schema

        async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
            return (instance_id or str(uuid4())), ToolResponse()

        async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs: Any) -> tuple[ToolResponse, float, dict]:
            return ToolResponse(text=""), 0.0, {}

        async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
            return 0.0

        async def release(self, instance_id: str, **kwargs: Any) -> None:
            return None


class TrajectoryStore:
    """Thread-safe trajectory tracker shared across veRL tool calls and reward scoring."""

    _lock = threading.Lock()
    _trajectories: dict[str, TrajectoryRecord] = {}
    _tool_suites: dict[tuple[str, str], GraphToolSuite] = {}
    _max_entries: int = 10000

    @classmethod
    def get_or_create_trajectory(cls, traj_key: str, query: str = "") -> TrajectoryRecord:
        with cls._lock:
            if traj_key not in cls._trajectories:
                if len(cls._trajectories) >= cls._max_entries:
                    oldest_key = next(iter(cls._trajectories))
                    cls._trajectories.pop(oldest_key, None)
                cls._trajectories[traj_key] = TrajectoryRecord(query=query)
            return cls._trajectories[traj_key]

    @classmethod
    def get_trajectory(cls, traj_key: str) -> TrajectoryRecord | None:
        with cls._lock:
            return cls._trajectories.get(traj_key)

    @classmethod
    def release(cls, instance_id: str) -> None:
        with cls._lock:
            cls._trajectories.pop(instance_id, None)

    @classmethod
    def register_tool_suite(cls, key: tuple[str, str], suite: GraphToolSuite) -> None:
        with cls._lock:
            cls._tool_suites[key] = suite

    @classmethod
    def get_tool_suite(cls, config: dict[str, Any]) -> GraphToolSuite:
        graph_path = str(config.get("graph_path", "data/processed/scigraph.json"))
        env_cfg_path = str(config.get("env_config_path", "configs/env_config.yaml"))
        cache_key = (graph_path, env_cfg_path)
        with cls._lock:
            if cache_key in cls._tool_suites:
                return cls._tool_suites[cache_key]

            graph = SciHeteroGraph.load_json(graph_path)
            env_cfg: dict[str, Any] = {}
            if Path(env_cfg_path).exists():
                env_cfg = yaml.safe_load(Path(env_cfg_path).read_text(encoding="utf-8")) or {}

            vlm_cfg = env_cfg.get("vlm", {})
            backend = vlm_cfg.get("backend", "openai_compatible")
            if backend == "mock":
                inner_vlm = MockVLMClient()
            else:
                inner_vlm = OpenAICompatibleVLMClient(
                    base_url=vlm_cfg.get("base_url", "http://127.0.0.1:24530/v1"),
                    model=vlm_cfg.get("model", "Qwen2.5-VL-7B-Instruct"),
                    api_key=vlm_cfg.get("api_key", "EMPTY"),
                    timeout_sec=float(vlm_cfg.get("timeout_sec", 60.0)),
                )
            vlm_client = DiskCachedVLMClient(
                inner=inner_vlm,
                cache_path=vlm_cfg.get("cache_path", "cache/vlm_cache.jsonl"),
            )
            suite = GraphToolSuite(
                graph=graph,
                vlm_client=vlm_client,
                tool_costs=env_cfg.get("tool_costs"),
                table_timeout_sec=float(env_cfg.get("table_sandbox", {}).get("timeout_sec", 2.0)),
            )
            cls._tool_suites[cache_key] = suite
            return suite


def _schema_for(tool_name: str) -> OpenAIFunctionToolSchema:
    for schema_dict in GraphToolSuite.get_openai_tool_schemas():
        if schema_dict["function"]["name"] == tool_name:
            return OpenAIFunctionToolSchema.model_validate(schema_dict)
    raise KeyError(f"Unknown tool schema '{tool_name}'")


def _serialize_trace(traj: TrajectoryRecord) -> dict[str, Any]:
    return {
        "visited_nodes": sorted(traj.visited_nodes),
        "total_cost": traj.total_cost,
        "vlm_calls": traj.vlm_calls,
        "table_calls": traj.table_calls,
        "graph_calls": traj.graph_calls,
        "invalid_calls": traj.invalid_calls,
        "malformed_loop": traj.malformed_loop,
        "steps": [
            {
                "tool": s.tool_name,
                "ok": s.ok,
                "cost": s.cost,
                "nodes": s.accessed_nodes,
            }
            for s in traj.steps
        ],
    }


def sign_tool_trace(payload: dict[str, Any]) -> str | None:
    """Only tool-side code holding the environment secret can issue text traces."""
    key = os.environ.get("SCIGRAPH_TRACE_HMAC_KEY")
    if not key:
        return None
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    signature = hmac.new(key.encode(), canonical.encode(), hashlib.sha256).hexdigest()
    return json.dumps({"payload": payload, "hmac": signature}, ensure_ascii=False, separators=(",", ":"))


class _BaseSciGraphVerlTool(BaseTool):
    """Shared BaseTool adapter bridging veRL's ToolAgentLoop lifecycle to GraphToolSuite."""

    TOOL_NAME: str = ""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        tool_schema: OpenAIFunctionToolSchema | None = None,
        tool_suite: GraphToolSuite | None = None,
    ) -> None:
        cfg = dict(config or {})
        schema = tool_schema or self.get_openai_tool_schema()
        self._injected_suite = tool_suite
        super().__init__(cfg, schema)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _schema_for(self.TOOL_NAME)

    def _suite(self) -> GraphToolSuite:
        if self._injected_suite is not None:
            return self._injected_suite
        return TrajectoryStore.get_tool_suite(self.config)

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        iid = instance_id or str(uuid4())
        create_kwargs = kwargs.get("create_kwargs") or {}
        query = str(kwargs.get("query") or create_kwargs.get("query") or "")
        TrajectoryStore.get_or_create_trajectory(iid, query=query)
        return iid, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs: Any) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        req_id = getattr(agent_data, "request_id", None) if agent_data is not None else None
        traj_key = str(req_id) if req_id else str(instance_id)

        traj = TrajectoryStore.get_or_create_trajectory(traj_key)
        result = self._suite().execute(self.TOOL_NAME, parameters)
        step = StepRecord(
            step_idx=len(traj.steps) + 1,
            tool_name=self.TOOL_NAME,
            arguments=dict(parameters),
            observation=result.observation,
            ok=result.ok,
            cost=result.cost,
            accessed_nodes=list(result.accessed_nodes),
        )
        traj.record_step(step)

        # Persist trace into agent_data.extra_fields if available (ToolAgentLoop lifecycle)
        if agent_data is not None and isinstance(getattr(agent_data, "extra_fields", None), dict):
            agent_data.extra_fields["scigraph_trace"] = _serialize_trace(traj)

        # Sign the cumulative trace: truncated earlier observations do not lose steps,
        # and repeated copies cannot manufacture additional calls or evidence.
        meta_payload = sign_tool_trace({
            "request_id": traj_key,
            "query": traj.query,
            "trace": _serialize_trace(traj),
        })
        obs_body = result.observation[:1800]
        response_text = obs_body
        if meta_payload is not None:
            response_text += f"\n[SCIGRAPH_TOOL_META:{meta_payload}]"

        metrics = {
            "ok": result.ok,
            "cost": result.cost,
            "num_accessed": len(result.accessed_nodes),
            "vlm_calls": traj.vlm_calls,
            "total_cost": traj.total_cost,
        }
        return ToolResponse(text=response_text), 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        # Releases per-call instance_id only; request_id trajectory remains intact across turns.
        TrajectoryStore.release(instance_id)


class SearchNodesTool(_BaseSciGraphVerlTool):
    TOOL_NAME = "search_nodes"


class JumpRefTool(_BaseSciGraphVerlTool):
    TOOL_NAME = "jump_ref"


class ExpandGraphTool(_BaseSciGraphVerlTool):
    TOOL_NAME = "expand_graph"


class QueryTablePythonTool(_BaseSciGraphVerlTool):
    TOOL_NAME = "query_table_python"


class InspectFigureVLMTool(_BaseSciGraphVerlTool):
    TOOL_NAME = "inspect_figure_vlm"
