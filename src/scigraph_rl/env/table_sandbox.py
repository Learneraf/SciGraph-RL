"""AST-validated Python sandbox for deterministic computation over structured TABLE nodes."""

from __future__ import annotations

import ast
import io
import json
import math
import multiprocessing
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

    nodes = list(ast.walk(tree))
    if len(code) > 16000 or len(nodes) > 2000:
        raise UnsafeCodeError("Code exceeds sandbox complexity limit.")
    def depth(node: ast.AST, level: int = 0) -> None:
        if level > 40:
            raise UnsafeCodeError("AST nesting is too deep.")
        for child in ast.iter_child_nodes(node):
            depth(child, level + 1)
    depth(tree)
    # An allowlist closes indirect pandas/numpy I/O and object-introspection paths too.
    allowed_attrs = set("""loc iloc at iat columns index shape size empty dtype dtypes
        str strip lower upper contains startswith endswith replace match fullmatch
        astype apply map dropna fillna isna notna isin between duplicated drop_duplicates
        idxmax idxmin max min sum mean median count nunique unique value_counts
        sort_values sort_index head tail copy round abs tolist to_dict items iterrows
        groupby agg reset_index rename where clip all any isfinite isnan sqrt log exp
        to_numeric DataFrame Series select_dtypes nlargest nsmallest get values""".split())
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.With, ast.Try, ast.Global, ast.Nonlocal)):
            raise UnsafeCodeError("Unsupported statement in table sandbox.")
        if isinstance(node, ast.Attribute) and node.attr not in allowed_attrs:
            raise UnsafeCodeError(f"Attribute '{node.attr}' is forbidden in table sandbox.")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"Identifier '{node.id}' is forbidden in table sandbox.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise UnsafeCodeError("Exponentiation is forbidden; use bounded numeric operations.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "pow":
            raise UnsafeCodeError("pow is forbidden in table sandbox.")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 1000000:
            raise UnsafeCodeError("Numeric literal exceeds sandbox limit.")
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


def _table_worker(conn: Any, table_grid: list[list[str]], code: str) -> None:
    """Child process: all allocations and C-extension calls die with this process."""
    try:
        df = grid_to_dataframe(table_grid)
        # Limit extra address space as well as time: fast allocations must not
        # exhaust the rollout worker's host before the parent can terminate us.
        try:
            import os
            import resource
            with open("/proc/self/statm", encoding="ascii") as statm:
                current_virtual = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            limit = current_virtual + 256 * 1024 * 1024
            if soft != resource.RLIM_INFINITY:
                limit = min(limit, soft)
            if hard != resource.RLIM_INFINITY:
                limit = min(limit, hard)
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        except (ImportError, OSError, ValueError):
            pass  # Hard process deadline remains enforced on non-Linux platforms.
        buf = io.StringIO()
        def captured_print(*args: Any, **kwargs: Any) -> None:
            output = io.StringIO()
            kwargs["file"] = output
            print(*args, **kwargs)
            text = output.getvalue()
            if buf.tell() + len(text) > 64000:
                raise UnsafeCodeError("stdout limit exceeded.")
            buf.write(text)
        builtins = dict(SAFE_BUILTINS, print=captured_print)
        exec_ns = {"__builtins__": builtins, "df": df, "pd": pd, "np": np, "math": math}
        conn.send({"ready": True})
        compiled = compile(validate_table_code(code), "<table_sandbox>", "exec")
        exec(compiled, exec_ns)
        result = exec_ns.get("result")
        if isinstance(result, np.generic):
            result = result.item()
        elif isinstance(result, (pd.Series, pd.DataFrame)):
            result = result.to_dict()
        if len(json.dumps(result, ensure_ascii=False)) > 1000000:
            raise UnsafeCodeError("Result exceeds sandbox output limit.")
        conn.send({"ok": True, "stdout": buf.getvalue().strip(), "result": result,
                   "columns": list(df.columns), "error": None})
    except Exception as exc:
        conn.send({"ok": False, "stdout": "", "result": None,
                   "columns": list(df.columns) if "df" in locals() else [],
                   "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def run_table_python(table_grid: list[list[str]], code: str, timeout_sec: float = 2.0) -> dict[str, Any]:
    """Run in a disposable process, enforcing a hard deadline even from worker threads.

    Spawn avoids forking pandas/Ray locks. The startup handshake excludes interpreter
    import latency from the execution budget. No process-global signal/stdout changes.
    """
    columns = list(grid_to_dataframe(table_grid).columns)
    def failure(error: str) -> dict[str, Any]:
        return {"ok": False, "stdout": "", "result": None, "columns": columns, "error": error}
    try:
        validate_table_code(code)
    except (UnsafeCodeError, RecursionError) as exc:
        return failure(str(exc))
    if timeout_sec <= 0:
        return failure("TimeoutError: timeout_sec must be positive.")
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_table_worker, args=(child, table_grid, code), daemon=True)
    try:
        worker.start()
        child.close()
        if not parent.poll(10.0):
            return failure("TimeoutError: table worker startup timed out.")
        ready = parent.recv()
        if not ready.get("ready"):
            return ready
        if not parent.poll(timeout_sec):
            return failure(f"TimeoutError: Table sandbox execution timed out after {timeout_sec}s.")
        return parent.recv()
    except (EOFError, OSError) as exc:
        return failure(f"Table worker failed: {exc}")
    finally:
        if worker.pid is not None:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=1.0)
            if worker.is_alive():
                worker.kill()
                worker.join()
        parent.close()
        child.close()
