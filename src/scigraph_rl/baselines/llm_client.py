"""Shared lightweight OpenAI-compatible chat client for baselines and synthesis."""

from __future__ import annotations

from typing import Any, Callable

import requests


ChatCallable = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]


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
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]
