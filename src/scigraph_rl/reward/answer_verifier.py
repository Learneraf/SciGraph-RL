"""Deterministic Python verifier for numeric, exact, set, and token-F1 answers."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def _normalize_text(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[\"'`]", "", s)
    s = re.sub(r"[^a-z0-9.%+\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_scalar_number(val: Any) -> tuple[float, bool] | None:
    """Parse a scalar number, returning (value, had_percent_sign)."""
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, False) if math.isfinite(f) else None
    s = str(val).strip()
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()
    s = s.replace(",", "")
    try:
        f = float(s)
        return (f, is_pct) if math.isfinite(f) else None
    except ValueError:
        return None


def _extract_last_number(text: str) -> tuple[float, bool] | None:
    """Extract numeric scalar from text (exact parse first, else final matched number)."""
    direct = _parse_scalar_number(text)
    if direct is not None:
        return direct
    matches = _NUMBER_RE.findall(str(text))
    if not matches:
        return None
    return _parse_scalar_number(matches[-1])


def _numeric_match(pred: Any, gold: Any, rel_tol: float = 0.02, abs_tol: float = 0.005) -> float:
    g_parsed = _parse_scalar_number(gold)
    if g_parsed is None:
        g_parsed = _extract_last_number(str(gold))
    p_parsed = _extract_last_number(str(pred))
    if g_parsed is None or p_parsed is None:
        return 0.0

    g_val, g_pct = g_parsed
    p_val, p_pct = p_parsed

    def _close(a: float, b: float) -> bool:
        return abs(a - b) <= max(abs_tol, rel_tol * max(abs(b), 1e-9))

    if _close(p_val, g_val):
        return 1.0
    # Handle 0.842 vs 84.2% representation when only one side carries explicit '%'
    if p_pct != g_pct:
        if p_pct and _close(p_val / 100.0, g_val):
            return 1.0
        if g_pct and _close(p_val * 100.0, g_val):
            return 1.0
    return 0.0


def _split_entities(val: Any) -> set[str]:
    if isinstance(val, (list, tuple, set)):
        items = [str(x) for x in val]
    else:
        items = re.split(r"[,;\n]+", str(val))
    return {_normalize_text(x) for x in items if _normalize_text(x)}


def _set_f1(pred_set: set[str], gold_set: set[str]) -> float:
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


def _token_f1(pred: str, gold: str) -> float:
    p_tokens = _normalize_text(pred).split()
    g_tokens = _normalize_text(gold).split()
    if not p_tokens and not g_tokens:
        return 1.0
    if not p_tokens or not g_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_tokens)
    rec = num_same / len(g_tokens)
    return 2.0 * prec * rec / (prec + rec)


def verify_answer(
    pred: str,
    gold: Any,
    answer_type: str = "auto",
    rel_tol: float = 0.02,
    abs_tol: float = 0.005,
) -> float:
    """Return a deterministic verification score in [0.0, 1.0]."""
    if pred is None or str(pred).strip() == "":
        return 0.0

    atype = answer_type.lower().strip()
    if atype == "auto":
        if isinstance(gold, (list, tuple, set)):
            atype = "set"
        elif _parse_scalar_number(gold) is not None:
            atype = "numeric"
        elif len(_normalize_text(str(gold)).split()) <= 4:
            atype = "exact"
        else:
            atype = "token_f1"

    if atype == "numeric":
        return _numeric_match(pred, gold, rel_tol=rel_tol, abs_tol=abs_tol)
    if atype == "set":
        return _set_f1(_split_entities(pred), _split_entities(gold))
    if atype == "exact":
        np_str = _normalize_text(str(pred))
        ng_str = _normalize_text(str(gold))
        if np_str == ng_str:
            return 1.0
        # Allow short exact target contained cleanly when prediction includes brief prefix
        return 1.0 if ng_str and re.search(rf"\b{re.escape(ng_str)}\b", np_str) and len(np_str.split()) <= len(ng_str.split()) + 4 else 0.0
    if atype == "token_f1":
        if _normalize_text(str(pred)) == _normalize_text(str(gold)):
            return 1.0
        return _token_f1(str(pred), str(gold))

    raise ValueError(f"Unsupported answer_type: {answer_type}")
