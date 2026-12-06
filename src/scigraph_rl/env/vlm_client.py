"""VLM client abstractions with persistent disk caching for high-throughput RL rollouts."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import mimetypes
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

def record_usage(usage):
    # Lazy import avoids env -> baselines -> env package initialization cycle.
    from scigraph_rl.baselines.llm_client import record_usage as record
    record(usage)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PDFIUM_LOCK = threading.Lock()


def _resolve_repo_path(path_str: str) -> Path:
    """Resolve image/cache paths seamlessly across host (/home/metax/agent) and container (/workspace)."""
    p = Path(path_str)
    if p.exists():
        return p
    normalized = path_str.replace("\\", "/")
    for prefix in ("/home/metax/agent/", "/workspace/"):
        if prefix in normalized:
            rel = normalized.split(prefix, 1)[1]
            candidate = _REPO_ROOT / rel
            if candidate.exists() or not p.is_absolute():
                return candidate
    if not p.is_absolute():
        return _REPO_ROOT / p
    return p


class BaseVLMClient(ABC):
    """Abstract interface for visual figure inspection."""

    @abstractmethod
    def inspect_figure(self, image_paths: list[str], caption: str, query: str) -> str | dict[str, Any]:
        """Inspect figure images and return an extracted visual observation."""


def _pil_to_data_url(pil_img: Any, max_side: int = 1024) -> str:
    """Resize oversized images and encode as RGB PNG data URL safe for Qwen2.5-VL."""
    if pil_img.mode not in ("RGB", "L"):
        pil_img = pil_img.convert("RGB")
    elif pil_img.mode == "L":
        pil_img = pil_img.convert("RGB")
    w, h = pil_img.size
    if w > max_side or h > max_side:
        pil_img.thumbnail((max_side, max_side))
    w, h = pil_img.size
    if w < 28 or h < 28:
        scale = max(28 / max(w, 1), 28 / max(h, 1))
        pil_img = pil_img.resize((max(28, int(w * scale)), max(28, int(h * scale))))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_image_data_url(path_str: str, max_side: int = 1024) -> str | None:
    """Encode a local image path as a base64 data URL (supporting PDF via fitz/pypdfium2 + PIL resize)."""
    path = _resolve_repo_path(path_str)
    if not path.exists():
        return None
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw: bytes | None = None
        try:
            import fitz  # type: ignore

            doc = fitz.open(str(path))
            if len(doc) > 0:
                raw = doc[0].get_pixmap(dpi=150).tobytes("png")
            doc.close()
        except Exception:
            raw = None

        if raw is None:
            try:
                import pypdfium2 as pdfium  # type: ignore

                with _PDFIUM_LOCK:
                    doc = pdfium.PdfDocument(str(path))
                    if len(doc) > 0:
                        pil_img = doc[0].render(scale=1.5).to_pil()
                        data_url = _pil_to_data_url(pil_img, max_side=max_side)
                    else:
                        data_url = None
                    doc.close()
                return data_url
            except Exception:
                return None

        if raw is None:
            return None
        try:
            from PIL import Image

            return _pil_to_data_url(Image.open(io.BytesIO(raw)), max_side=max_side)
        except Exception:
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:image/png;base64,{b64}"

    if suffix in (".eps", ".ps"):
        return None

    try:
        from PIL import Image

        with Image.open(path) as im:
            return _pil_to_data_url(im, max_side=max_side)
    except Exception:
        mime, _ = mimetypes.guess_type(str(path))
        if not mime or not mime.startswith("image/"):
            mime = "image/png"
        raw_bytes = path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime};base64,{b64}"


class OpenAICompatibleVLMClient(BaseVLMClient):
    """Calls a local vllm-metax OpenAI-compatible VLM endpoint via requests."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:24530/v1",
        model: str = "Qwen2.5-VL-7B-Instruct",
        api_key: str = "EMPTY",
        timeout_sec: float = 60.0,
        max_tokens: int = 512,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens

    def inspect_figure(self, image_paths: list[str], caption: str, query: str) -> str | dict[str, Any]:
        try:
            return self._inspect_figure(image_paths, caption, query)
        except (requests.RequestException, TimeoutError) as exc:
            record_usage(None)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _inspect_figure(self, image_paths: list[str], caption: str, query: str) -> str | dict[str, Any]:
        prompt_text = (
            "You are a precise scientific figure reader. Answer strictly based on the visual "
            "axes, legends, curves, bars, and caption. Do not guess values you cannot read.\n"
            f"Figure Caption: {caption}\nQuestion: {query}"
        )
        # Cap attached images per call and downscale multi-panel plots to stay well under max_model_len.
        selected_paths = list(image_paths)[:2]
        side_limit = 960 if len(selected_paths) > 1 else 1024
        content: list[dict] = [{"type": "text", "text": prompt_text}]
        attached = 0
        for img_path in selected_paths:
            data_url = _encode_image_data_url(img_path, max_side=side_limit)
            if data_url is not None:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                attached += 1
        if attached == 0:
            return {"ok": False, "error": f"Image files missing: {image_paths}"}

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_sec,
        )
        if resp.status_code == 400:
            record_usage(None)  # Failed HTTP request has no reported usage.
            # Retry safely with single compact image before falling back
            small_url = _encode_image_data_url(selected_paths[0], max_side=640)
            if small_url is not None:
                retry_payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": [{"type": "text", "text": prompt_text[:1200]}, {"type": "image_url", "image_url": {"url": small_url}}]}],
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=retry_payload,
                    timeout=self.timeout_sec,
                )
        if resp.status_code >= 400:
            record_usage(None)
            return {"ok": False, "error": f"HTTP {resp.status_code}"}
        resp.raise_for_status()
        data = resp.json()
        record_usage(data.get("usage"))
        return data["choices"][0]["message"]["content"].strip()


class MockVLMClient(BaseVLMClient):
    """Deterministic mock VLM client for offline unit tests and reproducible smoke demos."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        handler: Callable[[list[str], str, str], str] | None = None,
    ) -> None:
        self.responses = dict(responses or {})
        self.handler = handler
        self.calls: list[dict] = []

    def inspect_figure(self, image_paths: list[str], caption: str, query: str) -> str | dict[str, Any]:
        self.calls.append({"image_paths": list(image_paths), "caption": caption, "query": query})
        if self.handler is not None:
            return self.handler(image_paths, caption, query)
        for key, value in self.responses.items():
            if key.lower() in query.lower() or key.lower() in caption.lower() or any(key in p for p in image_paths):
                return value
        return f"[MockVLM Observation] Caption='{caption}' | Query='{query}'"


class DiskCachedVLMClient(BaseVLMClient):
    """Thread-safe JSONL-backed VLM cache so repeated RL rollouts avoid redundant VLM calls."""

    def __init__(self, inner: BaseVLMClient, cache_path: str | Path) -> None:
        self.inner = inner
        self.cache_path = _resolve_repo_path(str(cache_path))
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        self.cache_hits = 0
        self.api_calls = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "key" in rec and "response" in rec:
                    self._cache[rec["key"]] = rec["response"]
            except json.JSONDecodeError:
                continue

    @staticmethod
    def _make_key(image_paths: Iterable[str], caption: str, query: str) -> str:
        norm_paths: list[str] = []
        for p in image_paths:
            rp = _resolve_repo_path(p)
            if rp.exists():
                resolved = rp.resolve()
                try:
                    norm_paths.append(str(resolved.relative_to(_REPO_ROOT.resolve())))
                except ValueError:
                    norm_paths.append(str(resolved))
            else:
                norm_paths.append(Path(p).name)
        payload = json.dumps(
            {"images": norm_paths, "caption": caption.strip(), "query": query.strip()},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def inspect_figure(self, image_paths: list[str], caption: str, query: str) -> str | dict[str, Any]:
        key = self._make_key(image_paths, caption, query)
        with self._lock:
            if key in self._cache:
                self.cache_hits += 1
                return self._cache[key]

        response = self.inner.inspect_figure(image_paths, caption, query)
        if isinstance(response, dict) and response.get("ok") is False:
            return response

        with self._lock:
            # Double-check in case another thread populated while waiting
            if key not in self._cache:
                self._cache[key] = response
                self.api_calls += 1
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
        return response
