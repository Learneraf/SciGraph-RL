"""Audit frozen SciRoute into additive v2 datasets; CPU-only, no model requests.

Install optional pymupdf to re-render the five original PDF assets. Checked-in
rasters are reusable only when both original PDF and rendered PNG hashes match.
The controls test visual encodings, not caption matching or numeric table QA.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image
import numpy as np

from scigraph_rl.graph.latex_macros import (numeric_table_slices, paper_macros,
    clean_expanded, require_same_metric)
from scigraph_rl.graph.schema import NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.env.vlm_client import _resolve_repo_path
try:
    from scripts.build_sciroute_qa import _format_num
except ModuleNotFoundError:  # Direct CLI: sys.path[0] is scripts/, not the repo root.
    from build_sciroute_qa import _format_num

ROOT = Path(__file__).resolve().parents[1]
MAIN = '2504.20595::tab:main_nlp'
FIGURE = '2504.20595::fig:fig1'


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def canonical_method(name: str) -> str:
    # The benchmark requests the method name; retain exact size in source facts.
    return 'ReasonIR' if name == 'ReasonIR-8B' else name


def table_slice(graph, nid: str, metric: str) -> dict:
    matches = [s for s in numeric_table_slices(graph.get_node(nid))
               if require_metric_match(s['metric_col'], metric)]
    if len(matches) != 1:
        raise ValueError(f'Expected one metric slice: {nid}, {metric}: {len(matches)}')
    return matches[0]


def require_metric_match(a, b):
    try:
        require_same_metric(a, b)
        return True
    except ValueError:
        return False


def select_row(sl: dict, name: str, query_type: str | None = None) -> dict:
    matches = [r for r in sl['records'] if canonical_method(r['name']) == canonical_method(name)
               and (query_type is None or r['conditions'].get('Query Type') == query_type)]
    if not matches:
        raise ValueError(f'No source row: {name}, {query_type}, {sl["metric_col"]}')
    # For legacy highest-entry comparisons the maximum across conditions is
    # intentional, and the selected condition is written explicitly in v2.
    return max(matches, key=lambda r: r['value'])


def fact(sl: dict, row: dict) -> dict:
    return dict(table_node_id=sl['table_node'].node_id, metric=sl['metric_col'], **deepcopy(row))


def fact_label(f: dict) -> str:
    return f["name"] + ''.join(f' ({k}: {v})' for k, v in f['conditions'].items())


def evaluate_facts(operation: str, facts: list[dict]) -> str:
    if operation == 'argmax':
        return canonical_method(max(facts, key=lambda f: f['value'])['name'])
    if len(facts) > 1:
        for other in facts[1:]:
            require_same_metric(facts[0]['metric'], other['metric'])
    values = [f['value'] for f in facts]
    if operation == 'lookup':
        result = values[0]
    elif operation == 'diff':
        result = abs(values[0] - values[1])
    elif operation == 'mean':
        result = sum(values) / len(values)
    elif operation == 'ratio':
        result = values[0] / values[1]
    else:
        raise ValueError(operation)
    return _format_num(result)


def attach_audit(item, operation, facts):
    item['answer'] = evaluate_facts(operation, facts)
    item['verification'] = {'operation': operation, 'facts': facts,
                            'source': 'macro_expanded_table', 'verified': True}
    return item


def audit_test_items(graph: SciHeteroGraph, original: list[dict]) -> list[dict]:
    out = []
    for old in original:
        item = deepcopy(old)
        tables = [nid for nid in item['gold_nodes'] if graph.get_node(nid).node_type == NodeType.TABLE]
        if not tables:
            out.append(item)
            continue
        question = item['question']
        if item['category'] == 'L2_cross_paper_table':
            # Replace invalid ARC/Avg-vs-MMLU tasks with distinct MMLU tasks on
            # the same paper pair. 64 keeps its named GRIT entry, using 74.7.
            target = {'test_l2tab_63': 'ReasonIR', 'test_l2tab_64': 'GRIT-7B',
                      'test_l2tab_65': 'Contriever'}[item['sample_id']]
            a, b = (table_slice(graph, nid, 'MMLU') for nid in tables)
            fa, fb = fact(a, select_row(a, 'ChatGPT-3.5')), fact(b, select_row(b, target))
            require_same_metric(fa['metric'], fb['metric'])
            item['question'] = (f"Cross-paper comparison (shared benchmark MMLU): in {tables[0]}, "
                f"compare the MMLU score for '{fact_label(fa)}' with the MMLU score for '{fact_label(fb)}' "
                f"in the ReasonIR paper (2504.20595), reached through the MMLU benchmark hub. "
                "What is the absolute difference between these MMLU scores?")
            item['table_specs'] = [{'metric_col': 'MMLU', 'name': f['name'], 'conditions': f['conditions']} for f in (fa, fb)]
            attach_audit(item, 'diff', [fa, fb])
        else:
            nid = tables[-1]
            high = re.search(r'achieves the highest (.+?)(?:\?|\. Return)', question)
            diff = re.search(r"absolute difference in (.+?) between '([^']+)' and '([^']+)'", question)
            if high:
                sl = table_slice(graph, nid, high[1])
                facts = [fact(sl, row) for row in sl['records']]
                if len({canonical_method(f['name']) for f in facts if f['value'] == facts[0]['value']}) != 1:
                    raise ValueError(f'Nonunique argmax: {item["sample_id"]}')
                if nid == MAIN:
                    item['question'] += (' Compare all Query Type conditions; return the method name without the model size suffix. '
                                         'Original question and Reason-query (rewritten query) are separate rows.')
                elif any(f['conditions'] for f in facts):
                    cond_cols = sorted({k for f in facts for k in f['conditions']})
                    item['question'] += f" Compare all explicitly labeled {' / '.join(cond_cols)} groups."
                attach_audit(item, 'argmax', facts)
            elif diff:
                sl = table_slice(graph, nid, diff[1])
                facts = [fact(sl, select_row(sl, diff[i])) for i in (2, 3)]
                if any(f['conditions'] for f in facts):
                    item['question'] = (f"In table {nid}, what is the absolute difference in {diff[1]} "
                                        f"between '{fact_label(facts[0])}' and '{fact_label(facts[1])}'?")
                attach_audit(item, 'diff', facts)
            else:
                raise ValueError(f'Unaudited table task: {item["sample_id"]}')
        # Expand question macros without changing paragraphs/IDs in the graph.
        for pid in item['paper_ids']:
            item['question'] = clean_expanded(item['question'], paper_macros(pid))
        out.append(item)
    return out


def build_dual_items(graph: SciHeteroGraph) -> list[dict]:
    """Only values/identities agreeing between the table and inspected fig1b.

    Figure GPQA GRIT=34.3, ReasonIR=38.3 conflict with table values; these
    numeric tasks are excluded. Contriever is not plotted and is excluded.
    """
    out = []
    def add(metric, operation, rows, query, argmax=False):
        sl = table_slice(graph, MAIN, metric)
        facts = [fact(sl, select_row(sl, name, condition)) for name, condition in rows]
        prefix = (f'In ReasonIR (2504.20595), use table tab:main_nlp or the {metric} panel in fig:fig1 '
                  '(the second image, fig1b.pdf). Query Type: ' + query + '. ')
        labels = [fact_label(f) for f in facts]
        if argmax:
            suffix = (f'Which retriever achieves the highest {metric}? Return the method name without model size. '
                      'Compare the table conditions specified above; the plotted winner has the same identity.')
        elif operation == 'lookup':
            suffix = f"What is the {metric} value for '{labels[0]}'?"
        elif operation == 'diff':
            suffix = f"What is the absolute difference in {metric} between '{labels[0]}' and '{labels[1]}'?"
        elif operation == 'mean':
            suffix = f"What is the arithmetic mean of the {metric} values for '{labels[0]}' and '{labels[1]}'?"
        else:
            suffix = f"What is the ratio of the {metric} value of '{labels[0]}' to that of '{labels[1]}'?"
        item = dict(sample_id=f'test_dual_{len(out)}', category='L1_dual_modal', paper_ids=['2504.20595'],
            question=prefix + suffix, gold_nodes=[MAIN], answer_type='exact' if argmax else 'numeric',
            figure_node_id=FIGURE, id_col='Retriever', metric_col=metric,
            alternative_gold_nodes=[[FIGURE]], query_type=query,
            visual_verification='Manually inspected original fig1b.pdf; numeric facts must agree with table.')
        out.append(attach_audit(item, operation, facts))
    # The chart MMLU bars are GRIT and ReasonIR with rewritten queries.
    mmlu = [('Closed-book', '-'), ('GRIT-7B', 'Reason-query'), ('ReasonIR', 'Reason-query')]
    gpqa = [('Closed-book', '-'), ('Search Engine', 'Original question')]
    for metric, rows, query in [('MMLU', mmlu, 'Reason-query (rewritten query); Closed-book uses -'),
                                 ('GPQA', gpqa, 'Original question; Closed-book uses -')]:
        for row in rows:
            add(metric, 'lookup', [row], query)
        for i, a in enumerate(rows):
            for b in rows[i+1:]:
                for op in ('diff', 'mean', 'ratio'):
                    add(metric, op, [b, a], query)
        # Identity only: GPQA's best retriever agrees although printed values differ.
        sl = table_slice(graph, MAIN, metric)
        condition = 'Reason-query' if metric == 'MMLU' else 'Original question'
        winners = [(r['name'], r['conditions'].get('Query Type')) for r in sl['records']
                   if r['conditions'].get('Query Type') in (condition, '-')]
        add(metric, 'argmax', winners, condition + ' (Closed-book uses -)', argmax=True)
    return out


# Original PDF coordinates, verified by direct inspection of the rendered plots.
# Each region isolates one marker/bar/legend swatch; no caption supplies these facts.
VISUAL_SPECS = [
    (FIGURE, 0, 'In the Basic region of the BRIGHT compute plot, what shape marks ReasonIR-8B?', 'triangle', (240.0,580.33,274.0,614.0), 'shape'),
    (FIGURE, 0, 'In the W/ Query Rewrite region of the BRIGHT compute plot, what shape marks ReasonIR-8B?', 'circle', (561.67,405.33,595.67,439.0), 'shape'),
    (FIGURE, 0, 'In the W/ LLM reranker region of the BRIGHT compute plot, what shape marks ReasonIR-8B?', 'square', (1244.0,182.0,1277.67,216.0), 'shape'),
    (FIGURE, 1, 'What color fills the GRIT-7B bars in the MMLU/GPQA bar chart?', 'pink', (515,24,530,39), 'color'),
    (FIGURE, 1, 'What color fills the SearchEngine (SE) bar in the GPQA panel?', 'orange', (47,73,61,87), 'color'),
    ('2503.09516::fig:apx:topk', 0, 'What color represents topk=1 in the retrieved-passages training plot?', 'blue', (365,194,402,199), 'color'),
    ('2503.09516::fig:apx:topk', 0, 'What color represents topk=3 in the retrieved-passages training plot?', 'orange', (365,223,402,229), 'color'),
    ('2503.09516::fig:apx:topk', 0, 'What color represents topk=5 in the retrieved-passages training plot?', 'green', (365,252,402,258), 'color'),
    ('2503.09516::fig:apx:grpo-num', 0, 'What color represents size=5 in the GRPO group-size training plot?', 'blue', (372,193,409,200), 'color'),
    ('2503.09516::fig:apx:grpo-num', 0, 'What color represents size=3 in the GRPO group-size training plot?', 'orange', (372,222,409,230), 'color'),
    ('2503.09516::fig:apx:grpo-num', 0, 'What color represents size=1 in the GRPO group-size training plot?', 'green', (372,251,409,259), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents Ours [t=0] in Rewards on Validation Set?', 'blue', (53,27,67,32), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents Ours [t=1] in Rewards on Validation Set?', 'orange', (53,40,67,45), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents Ours [t=2] in Rewards on Validation Set?', 'green', (53,53,67,58), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents Ours [t=3] in Rewards on Validation Set?', 'red', (53,66,67,71), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents Ours [t=4] in Rewards on Validation Set?', 'purple', (137,27,152,32), 'color'),
    ('2402.18571::fig:validation-reward', 0, 'What color represents SFT [Zephyr-β] in Rewards on Validation Set?', 'pink', (141,51,147,57), 'color'),
]

PALETTE = {'blue': (31,119,180), 'orange': (255,127,14), 'green': (44,160,44),
           'red': (214,39,40), 'purple': (148,103,189), 'pink': (227,119,194)}


def pixel_observation(image_path: Path, bbox_px: list[int], kind: str) -> dict:
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert('RGB').crop(tuple(bbox_px)))[:, :, :3].astype(float)
    if kind == 'shape':
        mask = (pixels[:,:,2] > 160) & (pixels[:,:,0] < 100) & (pixels[:,:,1] > 40) & (pixels[:,:,1] < 180)
        fill = float(mask.mean())
        answer = 'triangle' if fill < 0.66 else 'circle' if fill < 0.91 else 'square'
        return {'answer': answer, 'foreground_fill_fraction': round(fill, 5)}
    # Color classification uses saturated pixels, discarding white/black text.
    mask = (pixels.max(axis=2) - pixels.min(axis=2) > 35)
    if mask.sum() < 3:
        raise ValueError(f'No visible colored mark in {image_path} {bbox_px}')
    rgb = np.median(pixels[mask], axis=0)
    # Pink in the ReasonIR chart is lighter than matplotlib tab:pink.
    palette = dict(PALETTE, light_pink=(255,182,193), reason_blue=(6,104,225), light_orange=(255,165,0))
    key = min(palette, key=lambda key: float(np.linalg.norm(rgb - palette[key])))
    answer = {'light_pink':'pink', 'reason_blue':'blue', 'light_orange':'orange'}.get(key, key)
    return {'answer': answer, 'median_rgb': [int(c) for c in rgb], 'colored_pixels': int(mask.sum())}



@lru_cache(maxsize=2)
def nonleakage_blocks(graph):
    blocks = []
    for node in graph.iter_nodes([NodeType.TABLE, NodeType.PARAGRAPH, NodeType.FIGURE]):
        if node.node_type == NodeType.FIGURE:
            texts = [str(node.metadata.get('caption', node.text))]
        else:
            texts = [node.text, json.dumps({k:v for k,v in node.metadata.items()
                                          if k in {'parsed_grid','markdown','caption','latex_raw'}}, ensure_ascii=False)]
        for text in texts:
            blocks.append((node.node_id, node.paper_id, clean_expanded(text, paper_macros(node.paper_id))))
    return blocks

def text_nonleakage(graph: SciHeteroGraph, item: dict) -> dict:
    """Strict target-paper absence + global fact co-occurrence check.

    Generic words like 'blue' elsewhere in a 116-paper corpus do not establish a
    target's encoding. Require the answer/aliases absent in ALL target-paper
    TABLE/PARAGRAPH content and FIGURE captions (including expanded macros),
    plus no global block expressing the subject and its encoding together.
    This is a conservative lexical test, not a semantic non-leakage proof.
    """
    gold = item['answer'].casefold()
    aliases = {'blue':['blue','bluish','cyan'], 'orange':['orange'], 'green':['green','greenish'],
               'purple':['purple','violet'], 'pink':['pink','magenta'], 'red':['red','reddish'],
               'triangle':['triangle','triangular'], 'circle':['circle','circular'],
               'square':['square','squared']}[gold]
    pattern = re.compile(r'\b(?:' + '|'.join(aliases) + r')\b', re.I)
    hits, global_facts = [], []
    subject = set(re.findall(r'[a-z0-9]+', item['visual_subject'].casefold()))
    blocks = nonleakage_blocks(graph)
    scanned = len(blocks)
    for nid, pid, text in blocks:
        if pattern.search(text):
            if pid in item['paper_ids']:
                hits.append(nid)
            if subject <= set(re.findall(r'[a-z0-9]+', text.casefold())):
                global_facts.append(nid)
    return {'passed': not hits and not global_facts, 'target_answer_hits': sorted(set(hits)),
            'global_fact_hits': sorted(set(global_facts)), 'scanned_blocks': scanned,
            'check': 'answer+aliases absent in target text; subject+encoding absent in all graph text',
            'limitations': 'Conservative lexical screen; manual figure review separately establishes visual fact.'}


def build_vision_items(graph, out_dir: Path) -> list[dict]:
    render_dir = out_dir / 'sciroute_v2_figures'
    render_dir.mkdir(exist_ok=True)
    manifest_path = render_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    result = []
    for nid, index, prompt, gold, bbox, kind in VISUAL_SPECS:
        node = graph.get_node(nid)
        path = _resolve_repo_path(node.metadata['image_paths'][index])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = f'{node.paper_id}_{path.stem}'
        raster = render_dir / (key + '.png')
        existing = manifest.get(key, {})
        if not (raster.exists() and existing.get('source_sha256') == digest and
                existing.get('render_sha256') == hashlib.sha256(raster.read_bytes()).hexdigest()):
            try:
                import pymupdf
            except ImportError as exc:
                raise RuntimeError('Install optional pymupdf to render original figures (CPU only).') from exc
            with pymupdf.open(path) as doc:
                page = doc[0]
                page.get_pixmap(matrix=pymupdf.Matrix(3,3), alpha=False).save(raster)
                manifest[key] = {'source_path': str(path.relative_to(ROOT)), 'source_sha256': digest,
                                 'render_sha256': hashlib.sha256(raster.read_bytes()).hexdigest(),
                                 'page_size': [page.rect.width, page.rect.height], 'scale': 3}
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        coords = [round(c * manifest[key]['scale']) for c in bbox]
        observed = pixel_observation(raster, coords, kind)
        if observed['answer'] != gold:
            raise ValueError(f'Visual gold mismatch for {nid}: {prompt}: {observed} != {gold}')
        item = {'sample_id': f'test_vision_v2_{len(result):02d}', 'category': 'vision_mandatory_encoding',
                'paper_ids': [node.paper_id], 'question': f'Inspect figure {nid}, image {index+1} ({path.name}). {prompt} '
                + ('Return one shape name.' if kind == 'shape' else 'Return one basic color name.'),
                'answer': gold, 'answer_type': 'exact', 'gold_nodes': [nid], 'figure_node_id': nid,
                'image_path': str(path.relative_to(ROOT)), 'image_index': index,
                'visual_subject': prompt.replace('What color represents ', '').replace('What color fills ', ''),
                'visual_verification': {'method': 'manual_render_review_and_independent_pixel_probe',
                     'source_sha256': digest, 'render_path': str(raster.relative_to(ROOT)),
                     'render_sha256': manifest[key]['render_sha256'], 'bbox_pdf': list(bbox),
                     'bbox_px': coords, 'kind': kind, **observed}}
        check = text_nonleakage(graph, item)
        if not check['passed']:
            raise ValueError(f'Text leakage for {item["sample_id"]}: {check}')
        item['nonleakage'] = check
        result.append(item)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    if len(result) < 16 or len({p for r in result for p in r['paper_ids']}) < 3:
        raise ValueError('Vision benchmark coverage below specification')
    return result


def verify_table_item(graph, item):
    audit = item.get('verification')
    if not audit:
        return
    for f in audit['facts']:
        sl = table_slice(graph, f['table_node_id'], f['metric'])
        rows = [r for r in sl['records'] if r['row_key'] == f['row_key']]
        if len(rows) != 1 or rows[0]['value'] != f['value'] or rows[0]['conditions'] != f['conditions']:
            raise ValueError(f'Source mismatch: {item["sample_id"]}: {f}')
    if evaluate_facts(audit['operation'], audit['facts']) != item['answer']:
        raise ValueError(f'Gold mismatch: {item["sample_id"]}')


def errata_for(dataset, before, after):
    previous, current = ({r['sample_id']: r for r in rows} for rows in (before, after))
    changes = []
    for sid in sorted(previous.keys() | current.keys()):
        old, new = previous.get(sid), current.get(sid)
        if old == new:
            continue
        reasons = []
        if new is None:
            reasons.append('Removed ambiguous or figure/table-inconsistent numeric dual task; no unique paired gold.')
        elif dataset == 'dual_visual':
            reasons.append('Replaced with macro-expanded, Query Type-specific task whose gold agrees with inspected fig1b; Contriever is absent from chart; GRIT GPQA=34.3 and ReasonIR GPQA=38.3 in chart conflict with table.')
        else:
            if sid in {'test_l2tab_63','test_l2tab_65'}:
                reasons.append('Cross-metric subtraction rejected; replace Avg/ARC vs MMLU with distinct identical-metric MMLU comparison on same held-out paper pair.')
            if sid == 'test_l2tab_64':
                reasons.append('GRIT-7B maximum MMLU is 74.7 (Reason-query), not first occurrence 74.1; 70.0 vs 74.7 gives 4.7.')
            if any(f['table_node_id'] == MAIN for f in new.get('verification',{}).get('facts',[])):
                reasons.append('Expand modelname=ReasonIR-8B and reasonq=Reason-query; preserve composite Retriever + Query Type rows; report base method as ReasonIR.')
            if sid in {'test_tab_max_39','test_tab_diff_40'}:
                reasons.append('Preserve Evaluate-with group keys: hybrid maximum Avg=64.0 (GPT4 Reason-query), BM25 maximum=53.2; old extraction retained only original-query rows.')
            reasons.append('Recompute from every macro-expanded numeric row; attach source row, condition keys, metric, operation and source values for audit.')
        changes.append({'dataset': dataset, 'sample_id': sid, 'change': 'removed' if new is None else 'added' if old is None else 'changed',
                        'changed_fields': sorted(k for k in (old or {}).keys() | (new or {}).keys() if (old or {}).get(k) != (new or {}).get(k)),
                        'reasons': reasons, 'before': old, 'after': new})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed')
    args = parser.parse_args()
    directory = args.data_dir
    graph = SciHeteroGraph.load_json(directory / 'sciroute_graph.json')
    old = read_jsonl(directory / 'sciroute_test.jsonl')
    old_dual = read_jsonl(directory / 'sciroute_test_dual_visual.jsonl')
    corrected, dual = audit_test_items(graph, old), build_dual_items(graph)
    pids = {p for r in old for p in r['paper_ids']}
    if len(pids) != 9 or pids != {p for r in corrected for p in r['paper_ids']}:
        raise ValueError('Frozen nine-paper split changed')
    for item in corrected + dual:
        verify_table_item(graph, item)
    vision = build_vision_items(graph, directory)
    for name, rows in [('sciroute_test_v2', corrected), ('sciroute_test_dual_visual_v2', dual),
                       ('sciroute_test_vision_mandatory_v2', vision)]:
        write_jsonl(directory / (name + '.jsonl'), rows)
    changes = errata_for('sciroute_test', old, corrected) + errata_for('dual_visual', old_dual, dual)
    stats = {'test_count':len(corrected), 'test_papers':sorted(pids), 'dual_visual_count':len(dual),
             'vision_mandatory_count':len(vision), 'vision_papers':sorted({p for r in vision for p in r['paper_ids']}),
             'table_items_verified':sum('verification' in r for r in corrected),
             'changed_gold_answers':sum(c['before'] is not None and c['after'] is not None and
                                       c['before']['answer'] != c['after']['answer'] for c in changes),
             'errata_records':len(changes)}
    source_inputs = {str((directory / name).relative_to(ROOT)):
                     hashlib.sha256((directory / name).read_bytes()).hexdigest()
                     for name in ('sciroute_graph.json', 'sciroute_test.jsonl', 'sciroute_test_dual_visual.jsonl')}
    for pid in sorted(pids):
        for path in sorted((ROOT / 'data/raw/arxiv_papers' / pid).rglob('*.tex')):
            source_inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    errata = {'version':2, 'source_inputs_sha256': source_inputs, 'frozen_source_sha256':hashlib.sha256((directory/'sciroute_test.jsonl').read_bytes()).hexdigest(),
              'stats':stats, 'changes':changes,
              'vision_additions':[r['sample_id'] for r in vision],
              'scientific_scope':'Vision encoding controls are not a measure of research-question reasoning; no claim of semantic non-leakage proof.',
              'figure_table_discrepancy':'ReasonIR fig1b.pdf GPQA: GRIT=34.3, ReasonIR=38.3; tab:main_nlp: GRIT=32.3/30.8, ReasonIR=38.4/35.4. No numeric alternate evidence accepted for mismatched entries.'}
    (directory/'sciroute_v2_errata.json').write_text(json.dumps(errata, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
