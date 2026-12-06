"""Bounded, non-executing expansion of paper-local LaTeX text macros.

Unknown commands are retained so consumers can reject unresolved cells rather
than silently omit a scientific method. No TeX engine or shell is executed.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

from .latex_builder import _extract_braced, _strip_latex_comments

ROOT = Path(__file__).resolve().parents[3]


def parse_macros(source: str) -> dict[str, tuple[int, str]]:
    source = _strip_latex_comments(source)
    definitions = {}
    pattern = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*(?:\{\s*(\\[A-Za-z@]+)\s*\}|(\\[A-Za-z@]+))\s*(?:\[(\d+)\])?\s*|\\def\s*(\\[A-Za-z@]+)((?:#[1-9])*)\s*")
    for match in pattern.finditer(source):
        pos = match.end()
        if pos >= len(source) or source[pos] != '{':
            continue  # Optional/default arguments are deliberately not guessed.
        body, end = _extract_braced(source, pos)
        if end <= pos:
            continue
        name = match[1] or match[2] or match[4]
        arity = int(match[3] or len(match[5] or '') // 2)
        definitions[name] = (arity, body)
    return definitions


@lru_cache(maxsize=256)
def paper_macros(paper_id: str, raw_root: str | None = None) -> dict[str, tuple[int, str]]:
    folder = Path(raw_root) if raw_root else ROOT / 'data/raw/arxiv_papers'
    definitions = {}
    for path in sorted((folder / paper_id).rglob('*.tex')):
        definitions.update(parse_macros(path.read_text(encoding='utf-8', errors='replace')))
    return definitions


def expand_macros(text: str, macros: dict[str, tuple[int, str]]) -> str:
    value = str(text)
    token = re.compile(r'\\[A-Za-z@]+')
    for _ in range(16):
        out, last = [], 0
        for match in token.finditer(value):
            if match.start() < last:
                continue
            definition = macros.get(match.group())
            if definition is None:
                continue
            arity, body = definition
            pos = match.end()
            args = []
            for _ in range(arity):
                while pos < len(value) and value[pos].isspace():
                    pos += 1
                if pos >= len(value) or value[pos] != '{':
                    break
                arg, pos = _extract_braced(value, pos)
                args.append(arg)
            if len(args) != arity:
                continue
            for i, arg in enumerate(args, 1):
                body = body.replace(f'#{i}', arg)
            out.extend((value[last:match.start()], body))
            last = pos
        out.append(value[last:])
        updated = ''.join(out)
        if updated == value:
            break
        if len(updated) > 1000000:
            raise ValueError('Macro expansion size limit')
        value = updated
    return value


def clean_expanded(text: str, macros: dict[str, tuple[int, str]]) -> str:
    value = expand_macros(text, macros)
    wrappers = re.compile(r'\\(?:textsc|textbf|textit|textrm|emph|underline|text|mathrm|mathbf|mathit)\s*\{')
    for _ in range(32):
        match = wrappers.search(value)
        if not match:
            break
        inner, end = _extract_braced(value, match.end() - 1)
        value = value[:match.start()] + inner + value[end:]
    value = re.sub(r'\\(?:xspace|small|footnotesize|scriptsize|bfseries)\b|\{\}', '', value)
    # Color command arguments are formatting, not prose color observations.
    value = re.sub(r'\\(?:textcolor|colorbox)\s*\{[^}]*\}', '', value)
    value = re.sub(r'\\color\s*\{[^}]*\}', '', value)
    value = value.replace(r'\%', '%').replace(r'\&', '&').replace(r'\_', '_').replace('~', ' ')
    return ' '.join(value.split())


def expanded_grid(node, raw_root: str | None = None) -> list[list[str]]:
    macros = paper_macros(node.paper_id, raw_root)
    return [[clean_expanded(c, macros) for c in row] for row in node.metadata.get('parsed_grid', [])]


def normalize_metric(metric: str) -> str:
    # Punctuation/case only: Avg, ARC, MMLU, MMLU-Pro remain distinct.
    return re.sub(r'[^a-z0-9@]+', '', metric.casefold())


def require_same_metric(first: str, second: str) -> str:
    key = normalize_metric(first)
    if not key or key != normalize_metric(second):
        raise ValueError(f'Cross-metric subtraction is invalid: {first!r} vs {second!r}')
    return key


def numeric_table_slices(node, raw_root: str | None = None) -> list[dict]:
    """Numeric slices preserving every (method, condition...) row, including groups.

    Numeric columns may contain missing values and multi-level header rows. A
    repeated full key with different values is rejected, never first-row-wins.
    """
    from scigraph_rl.env.table_sandbox import _try_parse_number
    grid = expanded_grid(node, raw_root)
    if not grid:
        return []
    width = len(grid[0])
    headers = [h or f'col_{i}' for i, h in enumerate(grid[0])]
    # Header-only/group rows have no numeric cells after the method label.
    data = [(i, list(row) + [''] * (width - len(row))) for i, row in enumerate(grid[1:], 1)
            if any(_try_parse_number(c) is not None for c in row[1:])]
    numeric = {j for j in range(1, width) if sum(_try_parse_number(row[j]) is not None for _, row in data) >= 3
               and all(_try_parse_number(row[j]) is not None or row[j] in {'', '-', '--', 'N/A', 'n/a'} for _, row in data)}
    condition_cols = [j for j in range(1, width) if j not in numeric and any(row[j] for _, row in data)]
    slices = []
    for col in sorted(numeric):
        records, group = [], ''
        seen = {}
        for i, row in enumerate(grid[1:], 1):
            row = list(row) + [''] * (width - len(row))
            if row[0].startswith('Evaluate with ') and not any(c for c in row[1:]):
                group = row[0].removeprefix('Evaluate with ')
                continue
            value = _try_parse_number(row[col])
            name = row[0]
            if value is None or not name or '\\' in name:
                continue
            conditions = {headers[j]: row[j] for j in condition_cols}
            if group:
                conditions['Query Type'] = group
            row_key = name + ''.join(f' | {k}: {v}' for k, v in conditions.items())
            record = {'name': name, 'row_key': row_key, 'conditions': conditions,
                      'value': value, 'source_row': i}
            if row_key in seen:
                if seen[row_key] != value:
                    raise ValueError(f'Ambiguous composite key in {node.node_id}: {row_key}')
                continue
            seen[row_key] = value
            records.append(record)
        if len(records) >= 3:
            records.sort(key=lambda r: r['value'], reverse=True)
            slices.append({'table_node': node, 'id_col': headers[0], 'metric_col': headers[col],
                           'records': records, 'rows_desc': [(r['row_key'], r['value']) for r in records]})
    return slices


def presentation_grid(node) -> list[list[str]]:
    """Flatten group headers into explicit condition cells for compact evidence.

    This is a display view; the original table and audit source-row indices stay
    intact. Multi-level numeric headers retain their most specific label.
    """
    from scigraph_rl.env.table_sandbox import _try_parse_number
    grid = expanded_grid(node)
    if not grid:
        return grid
    headers = list(grid[0])
    first_data = next((i for i, row in enumerate(grid[1:], 1)
                       if any(_try_parse_number(c) is not None for c in row[1:])), len(grid))
    for row in grid[1:first_data]:
        if not row[0] and any(row[1:]):
            headers = [specific or parent for parent, specific in zip(headers, row)]
    grouped = any(row[0].startswith('Evaluate with ') and not any(row[1:]) for row in grid[1:])
    rows, group = [], ''
    for row in grid[1:]:
        if row[0].startswith('Evaluate with ') and not any(row[1:]):
            group = row[0].removeprefix('Evaluate with ')
            continue
        if not any(_try_parse_number(c) is not None for c in row[1:]):
            continue
        rows.append([row[0], group, *row[1:]] if grouped else row)
    if not rows:
        return grid
    return [[headers[0] or 'Method', 'Query Type', *headers[1:]] if grouped else headers, *rows]
