"""AST-validated Python sandbox for deterministic computation over structured TABLE nodes."""

from __future__ import annotations

import ast
import io
import math
import signal
import threading
from contextlib import redirect_stdout
from typing import Any

import numpy as np
import pandas as pd


class UnsafeCodeError(ValueError):
    """Raised when table sandbox code violates AST safety rules."""


FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "os",
    "sys",
    "subprocess",
    "pathlib",
    "shutil",
    "socket",
}

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def validate_table_code(code: str) -> ast.Module:
    """Parse and AST-validate sandboxed Python code."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCodeError(f"SyntaxError: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("Import statements are forbidden in table sandbox.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise UnsafeCodeError(f"Dunder attribute access '{node.attr}' is forbidden.")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"Identifier '{node.id}' is forbidden in table sandbox.")
    return tree


def _try_parse_number(val: str) -> float | None:
    """Convert cell strings like '84.2%', '1,234', '-0.15' into floats if cleanly numeric."""
    s = str(val).strip()
    if not s or s in ("-", "--", "N/A", "n/a", "NA"):
        return None
    s_clean = s.replace(",", "")
    if s_clean.endswith("%"):
        s_clean = s_clean[:-1].strip()
    try:
        num = float(s_clean)
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def grid_to_dataframe(table_grid: list[list[str]]) -> pd.DataFrame:
    """Convert a 2D string grid (header row + data rows) into a numeric-friendly pandas DataFrame."""
    if not table_grid:
        return pd.DataFrame()
    if len(table_grid) == 1:
        return pd.DataFrame(columns=[str(c).strip() for c in table_grid[0]])

    raw_headers = [str(c).strip() or f"col_{i}" for i, c in enumerate(table_grid[0])]
    # Deduplicate column headers cleanly
    seen: dict[str, int] = {}
    headers: list[str] = []
    for h in raw_headers:
        if h in seen:
            seen[h] += 1
            headers.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 0
            headers.append(h)

    width = len(headers)
    body = [list(r[:width]) + [""] * max(0, width - len(r)) for r in table_grid[1:]]
    df = pd.DataFrame(body, columns=headers)

    for col in df.columns:
        non_empty = [v for v in df[col].tolist() if str(v).strip() not in ("", "-", "--", "N/A", "n/a", "NA")]
        if not non_empty:
            continue
        parsed = [_try_parse_number(v) for v in non_empty]
        if all(p is not None for p in parsed):
            df[col] = df[col].apply(lambda x: _try_parse_number(str(x)))
    return df


def run_table_python(table_grid: list[list[str]], code: str, timeout_sec: float = 2.0) -> dict[str, Any]:
    """Execute AST-validated Python over `df` built from `table_grid`.

    Returns {'ok': bool, 'stdout': str, 'result': Any, 'columns': list[str], 'error': str | None}.
    """
    try:
        tree = validate_table_code(code)
    except UnsafeCodeError as exc:
        return {"ok": False, "stdout": "", "result": None, "columns": [], "error": str(exc)}

    df = grid_to_dataframe(table_grid)
    exec_globals: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": df,
        "pd": pd,
        "np": np,
        "math": math,
    }
    exec_locals: dict[str, Any] = {}
    buf = io.StringIO()

    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    old_handler = None
    if use_alarm and timeout_sec > 0:
        def _on_timeout(signum: int, frame: Any) -> None:
            raise TimeoutError(f"Table sandbox execution timed out after {timeout_sec}s.")

        old_handler = signal.signal(signal.SIGALRM, _on_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)

    try:
        compiled = compile(tree, "<table_sandbox>", "exec")
        with redirect_stdout(buf):
            exec(compiled, exec_globals, exec_locals)
        result = exec_locals.get("result", exec_globals.get("result"))
        if isinstance(result, (np.generic,)):
            result = result.item()
        elif isinstance(result, (pd.Series, pd.DataFrame)):
            result = result.to_dict()
        return {
            "ok": True,
            "stdout": buf.getvalue().strip(),
            "result": result,
            "columns": list(df.columns),
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "stdout": buf.getvalue().strip(),
            "result": None,
            "columns": list(df.columns),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if use_alarm and timeout_sec > 0:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
