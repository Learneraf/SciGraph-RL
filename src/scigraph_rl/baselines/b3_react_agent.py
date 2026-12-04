"""B3: Zero-shot Prompt Graph Agent (ReAct / Tool-Calling over SciGraphEnv)."""

from __future__ import annotations

import json
import re
from typing import Any

from scigraph_rl.env.graph_env import SciGraphEnv, TrajectoryRecord
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.reward.reward_fn import parse_final_response

from .llm_client import ChatCallable


SYSTEM_PROMPT = (
    "You are a scientific multimodal graph exploration agent. You have 5 tools over a native paper graph:\n"
    "- search_nodes (low cost): find candidate nodes.\n"
    "- jump_ref (low cost): traverse REFERS_TO / REFERENCED_BY / NEXT links.\n"
    "- expand_graph (low cost): follow CITES / CITED_BY / BENCHMARK hubs across papers.\n"
    "- query_table_python (low cost): run Python on TABLE DataFrames.\n"
    "- inspect_figure_vlm (HIGH cost): inspect FIGURE images only when visual trends/values are missing.\n"
    "When ready, stop calling tools and respond strictly with <answer>...</answer> and <citations>[...]</citations>."
)


def _extract_tag_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Fallback parser for models emitting one or more <tool_call>{...}</tool_call> tags."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for raw_json in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL):
        try:
            payload = json.loads(raw_json)
            name = str(payload["name"])
            args = payload.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                calls.append((name, dict(args)))
        except Exception:
            continue
    return calls


class PromptReActGraphAgent:
    """Zero-shot ReAct loop on SciGraphEnv (supports native OpenAI tool_calls or <tool_call> tags)."""

    def __init__(self, env: SciGraphEnv, chat_fn: ChatCallable, max_turns: int | None = None) -> None:
        self.env = env
        self.chat_fn = chat_fn
        self.max_turns = max_turns or env.max_steps

    def run(self, query: str) -> TrajectoryRecord:
        self.env.reset(query)
        schemas = GraphToolSuite.get_openai_tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]

        for _ in range(self.max_turns):
            msg = self.chat_fn(messages, schemas)
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = dict(raw_args)
                    else:
                        args = {}
                    res = self.env.step(name, args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", name),
                            "name": name,
                            "content": res.observation[:1800],
                        }
                    )
                continue

            content = str(msg.get("content") or "")
            tag_calls = _extract_tag_tool_calls(content)
            if tag_calls:
                messages.append({"role": "assistant", "content": content})
                obs_blocks: list[str] = []
                for name, args in tag_calls:
                    res = self.env.step(name, args)
                    obs_blocks.append(f"<tool_response>\n{res.observation[:1800]}\n</tool_response>")
                messages.append({"role": "user", "content": "\n".join(obs_blocks)})
                continue

            ans, cits, fmt_ok = parse_final_response(content)
            return self.env.finalize(ans, cits, format_valid=fmt_ok)

        # Budget exhausted: force final turn without tools
        messages.append(
            {
                "role": "user",
                "content": "Step limit reached. Provide final <answer>...</answer> and <citations>[...]</citations> now.",
            }
        )
        msg = self.chat_fn(messages, None)
        ans, cits, fmt_ok = parse_final_response(str(msg.get("content") or ""))
        return self.env.finalize(ans, cits, format_valid=fmt_ok)
