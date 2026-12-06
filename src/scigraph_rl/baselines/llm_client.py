"""Shared lightweight OpenAI-compatible chat client for baselines and synthesis."""

from __future__ import annotations

from typing import Any, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from contextlib import contextmanager
import time
import threading

import requests


ChatCallable = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]


@dataclass
class UsageTracker:
    """Per-item context; ContextVar isolates concurrent evaluation workers.

    Missing server usage is unknown (null), never an estimated token count.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    complete: bool = True
    vlm_latency_sec: float = 0.0
    requests: int = 0

    def add(self, usage: dict | None) -> None:
        self.requests += 1
        keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
        if not usage or any(not isinstance(usage.get(k), int) for k in keys):
            self.complete = False
            return
        for key in keys:
            setattr(self, key, getattr(self, key) + usage[key])


_ACTIVE_USAGE: ContextVar[UsageTracker | None] = ContextVar('scigraph_item_usage', default=None)


def record_usage(usage: dict | None) -> None:
    tracker = _ACTIVE_USAGE.get()
    if tracker is not None:
        tracker.add(usage)


@contextmanager
def track_usage():
    tracker = UsageTracker()
    token = _ACTIVE_USAGE.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_USAGE.reset(token)


class MeteredVLMClient:
    """Measure actual inspect time, including cache lookup, without changing results."""
    def __init__(self, inner):
        self.inner = inner

    def inspect_figure(self, image_paths, caption, query):
        start = time.perf_counter()
        try:
            return self.inner.inspect_figure(image_paths, caption, query)
        finally:
            tracker = _ACTIVE_USAGE.get()
            if tracker is not None:
                tracker.vlm_latency_sec += time.perf_counter() - start


class OpenAICompatibleChatClient:
    """Zero-SDK OpenAI-compatible chat/tool-calling client via requests."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:24529/v1",
        model: str = "qwen2.5-coder-1.5b-instruct",
        api_key: str = "EMPTY",
        timeout_sec: float = 60.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._local = threading.local()

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        start = time.perf_counter()
        data = None
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions", headers=headers,
                json=payload, timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]
        finally:
            usage = data.get("usage") if isinstance(data, dict) else None
            record_usage(usage)
            self._local.last_metrics = dict(usage or {}, latency_sec=time.perf_counter() - start,
                                           token_usage_complete=bool(usage) and all(isinstance(usage.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens")))

    @property
    def last_metrics(self) -> dict[str, Any]:
        return getattr(self._local, "last_metrics", {})
