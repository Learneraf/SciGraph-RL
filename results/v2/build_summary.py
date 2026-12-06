"""Build auditable v2 tables from measured per-item outputs, never estimates."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/v2'
METHODS = ['b1','b1_fulltext','b3','b5_clean','b4_matched_clean','ours_grpo_clean','ours_no_edges_clean',
           'b5_exploratory','b4_matched_exploratory','ours_grpo_exploratory','ours_g15_exploratory']
DATASETS = ['sciroute_v2','sciroute_dual_visual_v2','sciroute_vision_mandatory_v2','m3sciqa','paperscope_v2']
FILES = dict(zip(DATASETS,['sciroute_test_v2.jsonl','sciroute_test_dual_visual_v2.jsonl',
                         'sciroute_test_vision_mandatory_v2.jsonl','ood_m3sciqa_test.jsonl','ood_paperscope_test_v2.jsonl']))
def item_key(dataset, row):
    return (row['category'], row['sample_id']) if dataset=='paperscope_v2' else row['sample_id']

items = {d:{item_key(d,r):r for r in [json.loads(l) for l in (ROOT/'data/processed'/f).read_text().splitlines() if l.strip()]} for d,f in FILES.items()}
results = {m:json.loads((OUT/f'eval_{m}_v2.json').read_text()) for m in METHODS if (OUT/f'eval_{m}_v2.json').exists()}
iterations = 10000
stats = {'bootstrap_iterations':iterations,'bootstrap_seed':42,'methods':{},'paired':{}}

def avg(rows,key):
    values=[r[key] for r in rows if isinstance(r.get(key),(int,float))]
    return sum(values)/len(values) if values else None

def ci(rows,key):
    if not rows or any(not isinstance(r.get(key),(int,float)) for r in rows): return None
    groups=defaultdict(list)
    for r in rows: groups[r['cluster']].append(r[key])
    if len(groups)<2: return None
    aggregates=[(sum(groups[k]),len(groups[k])) for k in sorted(groups)]
    rng=random.Random(42)
    samples=[]
    for _ in range(iterations):
        chosen=rng.choices(aggregates,k=len(aggregates))
        samples.append(sum(x for x,n in chosen)/sum(n for x,n in chosen))
    samples.sort()
    return dict(mean=avg(rows,key),low=samples[int(.025*iterations)],high=samples[int(.975*iterations)],
                n=len(rows),clusters=len(groups),probability_positive=sum(s>0 for s in samples)/iterations)

def fmt(v): return 'N/A' if v is None else f'{v:.4f}'
def cif(v): return 'N/A' if v is None else f"{v['mean']:.4f} [{v['low']:.4f}, {v['high']:.4f}]"
lines=['# Phase 4 Step 2A: full v2 checkpoint re-evaluation','',
       f'Completed method configurations: {len(results)}/11. All five datasets are evaluated at max_turns=7, workers=4. '
       'The policy servers run sequentially on GPU 2 in `scigraph-rl-train`, with model name `policy`, port 24535, '
       'bfloat16, eager execution, Hermes tool parsing, max_model_len=12288, and GPU memory utilization 0.85. '
       'The pre-existing VLM service on port 24530 supplies visual calls and live Stage 2.','',
       '## Dataset and statistical definitions','',
       '| Dataset | Samples | Scope |','|---|---:|---|']
scopes=['Nine held-out papers; audited v2 answers; macro expansion in memory',
        'Audited table/figure agreement and disambiguated query conditions',
        'Pixel-verified encoding questions with textual nonleakage checks',
        'Frozen 50-sample OOD split; exact and open-answer denominators separated',
        '40 frozen questions; corpus-only 500-paper title index plus unsupervised title-term hubs']
for d,scope in zip(DATASETS,scopes): lines.append(f'| {d} | {len(items[d])} | {scope} |')
lines += ['',f'95% percentile cluster bootstrap intervals use {iterations:,} draws with seed 42, resampling nine '
          'primary-anchor paper clusters with replacement and retaining all questions within each selected cluster. '
          'Multi-paper questions are assigned to their first `paper_ids` entry. Estimates are sample-weighted. '
          'Paired intervals align exact sample IDs and use the same paper assignment. These intervals describe '
          'the observed inference run; they do not measure training-seed variability. Scores use the harness answer verifier. '
          'All rates are fractions, and calls/question is distinct from the fraction of questions with a VLM call. '
          'PaperScope contains 40 rows but 36 distinct bare sample IDs: IDs 120, 194, 130, and 66 each recur in two '
          'different categories. Completeness checks use `(category, sample_id)` for PaperScope and retain all 40 rows.','',
          '## SciRoute v2: 9-paper clustered intervals','',
          '| Method | N / papers | Accuracy [95% CI] | Evidence F1 [95% CI] | VLM calls/question [95% CI] | Format valid |',
          '|---|---:|---|---|---|---:|']
clustered={}
for m,payload in results.items():
    assert set(payload['datasets'])==set(DATASETS),m
    for d,res in payload['datasets'].items():
        ids=[item_key(d,r) for r in res['predictions']]
        assert len(ids)==len(set(ids)) and set(ids)==set(items[d]),(m,d)
    rows=[dict(r,cluster=items['sciroute_v2'][r['sample_id']]['paper_ids'][0]) for r in payload['datasets']['sciroute_v2']['predictions']]
    assert len({r['cluster'] for r in rows})==9
    clustered[m]={r['sample_id']:r for r in rows}
    stats['methods'][m]={k:ci(rows,k) for k in ['acc','evid_f1','vlm_calls','latency_sec','total_tokens']}
    s=payload['datasets']['sciroute_v2']['summary']
    c=stats['methods'][m]
    lines.append(f"| {m} | {len(rows)} / 9 | {cif(c['acc'])} | {cif(c['evid_f1'])} | {cif(c['vlm_calls'])} | {fmt(s['format_valid_rate'])} |")
lines += ['','## Paired SciRoute v2 differences: Ours minus comparator','',
          '| Init | Comparator | Metric | Difference [95% CI] | P(bootstrap difference > 0) | N / papers |',
          '|---|---|---|---|---:|---:|']
for init in ['clean','exploratory']:
    ours=f'ours_grpo_{init}'
    for other in [f'b4_matched_{init}',f'b5_{init}']:
        if ours not in clustered or other not in clustered: continue
        a,b=clustered[ours],clustered[other]
        assert set(a)==set(b)
        pair=ours+' minus '+other
        stats['paired'][pair]={}
        for k in ['acc','evid_f1','vlm_calls','latency_sec','total_tokens']:
            ds=[dict(cluster=a[s]['cluster'],delta=a[s][k]-b[s][k]) for s in a if a[s][k] is not None and b[s][k] is not None]
            interval=ci(ds,'delta') if len(ds)==len(a) else None
            stats['paired'][pair][k]=interval
            lines.append(f"| {init} | {other} | {k} | {cif(interval)} | {fmt(interval['probability_positive'] if interval else None)} | {len(ds)} / 9 |")
lines += ['','Positive latency, token, and VLM-call differences mean Ours uses more resources. Bootstrap sign probabilities '
          'are descriptive and are not multiplicity-adjusted hypothesis-test p-values.','',
          '## Dual visual and vision mandatory v2','',
          '`vlm_calls` counts attempted inspect_figure_vlm tool invocations, including invalid calls rejected before '
          'the VLM client is reached. VLM question rate is the fraction with at least one such attempt. '
          'These rates do not certify a successful image inspection. Live HTTP requests are independently audited; '
          'cache hits and pre-API validation failures can both reduce HTTP request counts.','',
          '| Method | Dual accuracy | Dual calls/question | Dual VLM question rate | Vision accuracy | Vision calls/question | Vision VLM question rate |',
          '|---|---:|---:|---:|---:|---:|---:|']
for m,p in results.items():
    values=[]
    for d in ['sciroute_dual_visual_v2','sciroute_vision_mandatory_v2']:
        rs=p['datasets'][d]['predictions']
        values += [avg(rs,'acc'),avg(rs,'vlm_calls'),sum(r['vlm_calls']>0 for r in rs)/len(rs)]
    lines.append('| '+m+' | '+' | '.join(map(fmt,values))+' |')
lines += ['','## M3SciQA: split answer scores and reference retrieval','',
          'The harness rank order is cited papers first, followed by successfully visited papers in chronological '
          'tool-observation order, deduplicated by paper. `reference_only_mrr` excludes the anchor from relevant papers '
          'but retains it in ranking positions. A separate visit-order-only MRR below removes citation prioritization '
          'to make the chronological interpretation explicit. Neither metric sorts paper IDs lexicographically.','',
          '| Method | Exact N | exact_match_acc | Open N | token_f1_open | reference_only_mrr (harness) | Visit-order-only reference MRR | Joint paper recall |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
for m,p in results.items():
    res=p['datasets']['m3sciqa'];s=res['summary'];rr=[]
    for r in res['predictions']:
        it=items['m3sciqa'][r['sample_id']]
        refs=set(it['gold_papers'])-{it.get('anchor_paper','')}
        ranked=list(dict.fromkeys(n.split('::',1)[0] for n in r['visited_nodes_ordered'] if n.split('::',1)[0]!='GLOBAL'))
        rr.append(next((1/i for i,pid in enumerate(ranked,1) if pid in refs),0))
    visit_rr=sum(rr)/len(rr)
    stats['methods'][m]['m3sciqa_visit_order_only_reference_mrr']=visit_rr
    lines.append(f"| {m} | {s['exact_count']} | {fmt(s['exact_match_acc'])} | {s['token_f1_count']} | {fmt(s['token_f1_open'])} | {fmt(s['reference_only_mrr'])} | {fmt(visit_rr)} | {fmt(s['joint_paper_recall'])} |")
lines += ['','## Leak-free PaperScope v2 retrieval','',
          'This benchmark uses titles and unsupervised title-term hubs, so retrieval is the primary interpretable '
          'outcome. Full scientific answer content is not present in the index. Recall/F1 use all deduplicated '
          'ranked papers; MRR uses the first relevant paper in harness order. The harness includes declared citations '
          'even when those nodes were not visited. Strict visit-order-only metrics are supplied alongside the unchanged '
          'harness metrics to expose this distinction. The corpus-only graph rebuild check establishes index nonleakage; '
          'it does not validate generated citations.','',
          '| Method | Paper recall (harness) | Paper F1 (harness) | MRR (harness) | Visit-only recall | Visit-only F1 | Visit-only MRR | Answer exact match | Answer token F1 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m,p in results.items():
    s=p['datasets']['paperscope_v2']['summary']
    visit_metrics=[]
    for r in p['datasets']['paperscope_v2']['predictions']:
        it=items['paperscope_v2'][item_key('paperscope_v2',r)]
        gold=set(it['gold_papers'])
        ranked=list(dict.fromkeys(n.split('::',1)[0] for n in r['visited_nodes_ordered'] if n.split('::',1)[0]!='GLOBAL'))
        pred=set(ranked);tp=len(pred&gold)
        recall=tp/len(gold) if gold else 1.0
        precision=tp/len(pred) if pred else 0.0
        f1=2*recall*precision/(recall+precision) if recall+precision else 0.0
        rr=next((1/i for i,pid in enumerate(ranked,1) if pid in gold),0)
        visit_metrics.append((recall,f1,rr))
    means=[sum(row[k] for row in visit_metrics)/len(visit_metrics) for k in range(3)]
    stats['methods'][m]['paperscope_visit_order_only']=dict(zip(['paper_recall','paper_f1','mrr'],means))
    stats['methods'][m]['unvisited_citation_item_counts']={d:sum(bool(set(r['cited_nodes'])-set(r['visited_nodes_ordered'])) for r in p['datasets'][d]['predictions']) for d in DATASETS}
    lines.append('| '+m+' | '+' | '.join(map(fmt,[s[k] for k in ['paper_recall','paper_f1','mrr']]+means+[s['em'],s['token_f1']]))+' |')
lines += ['','## Measured latency and token usage','',
          'Latency is wall-clock seconds measured around each complete item at four concurrent workers, including '
          'tool work and HTTP requests. Tokens are server-reported prompt plus completion tokens across policy and '
          'live VLM requests. Unreported usage remains unknown, never estimated. Each method starts with its own new '
          'VLM cache under results/v2; cache hits within a run can reduce live requests. Cache lookup time remains '
          'included in measured latency; cache hits consume no new API tokens. No previous Phase 3 cache is loaded.','',
          'Within each checkpoint group the same server is reused (B1/B1_fulltext/B3 and clean Ours/no-edges). '
          'Default vLLM prefix caching can therefore be warm for later tasks. These are measured deployment latencies, '
          'not a controlled cold-cache or dedicated-VLM timing experiment. Server-reported token counts include logical '
          'prompt tokens even when a prefix is cached.','',
          '| Method | Dataset | avg_latency_sec | avg_vlm_latency_sec | avg_total_tokens | Sum total_tokens (known items) | Usage complete items / N | Dataset elapsed sec |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
for m,p in results.items():
    for d in DATASETS:
        s=p['datasets'][d]['summary'];rs=p['datasets'][d]['predictions']
        known=[r['total_tokens'] for r in rs if r['total_tokens'] is not None]
        complete=sum(r['token_usage_complete'] for r in rs)
        lines.append(f"| {m} | {d} | {fmt(s['avg_latency_sec'])} | {fmt(s['avg_vlm_latency_sec'])} | {fmt(s['avg_total_tokens'])} | {sum(known) if known else 'N/A'} | {complete} / {len(rs)} | {fmt(s['elapsed_sec'])} |")
lines += ['','## HTTP and prediction anomalies','',
          '| Method | HTTP requests | Non-200 / exceptions | Length-limited responses | Empty answers | Invalid format | Incomplete usage items |',
          '|---|---:|---:|---:|---:|---:|---:|']
audit_stats={}
for m,p in results.items():
    path=OUT/f'http_{m}.jsonl'
    audit=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    rows=[r for d in DATASETS for r in p['datasets'][d]['predictions']]
    errors=[a for a in audit if a.get('status_code')!=200]
    length=sum('length' in a.get('finish_reasons',[]) for a in audit)
    audit_stats[m]=dict(requests=len(audit),errors=errors,length_limited=length,
                        requests_by_model=dict(Counter(a.get('model') for a in audit)),
                        syntax_warning_count=(OUT/f'{m}.log').read_text().count('SyntaxWarning:'),
                        length_limited_by_model=dict(Counter(a.get('model') for a in audit if 'length' in a.get('finish_reasons',[]))),
                        http_reported_total_tokens=sum((a.get('usage') or {}).get('total_tokens',0) for a in audit),
                        prediction_known_total_tokens=sum(r['total_tokens'] for r in rows if r['total_tokens'] is not None),
                        empty_answers=sum(not str(r['pred_answer']).strip() for r in rows),
                        invalid_format=sum(not r['format_valid'] for r in rows),
                        incomplete_usage_items=sum(not r['token_usage_complete'] for r in rows))
    a=audit_stats[m]
    if not a['incomplete_usage_items']:
        assert a['http_reported_total_tokens']==a['prediction_known_total_tokens'], (m,a)
    lines.append(f"| {m} | {len(audit)} | {len(errors)} | {length} | {a['empty_answers']} | {a['invalid_format']} | {a['incomplete_usage_items']} |")
stats['http_audit']=audit_stats
stats['aggregate']=dict(benchmark_configurations=len(results),dataset_evaluations=sum(len(p['datasets']) for p in results.values()),
    predictions=sum(len(d['predictions']) for p in results.values() for d in p['datasets'].values()),
    audited_benchmark_requests=sum(a['requests'] for a in audit_stats.values()),
    non_200_or_exception_requests=sum(len(a['errors']) for a in audit_stats.values()),
    incomplete_usage_items=sum(a['incomplete_usage_items'] for a in audit_stats.values()),
    http_reported_total_tokens=sum(a['http_reported_total_tokens'] for a in audit_stats.values()),
    prediction_known_total_tokens=sum(a['prediction_known_total_tokens'] for a in audit_stats.values()))
lines += ['', 'Aggregate benchmark verification:','```json',json.dumps(stats['aggregate'],indent=2),'```','']
lines += ['', '| Method | M3SciQA items with unvisited declared node citations / 50 | PaperScope items with unvisited declared node citations / 40 |',
          '|---|---:|---:|']
for m in results:
    counts=stats['methods'][m]['unvisited_citation_item_counts']
    lines.append(f"| {m} | {counts['m3sciqa']} | {counts['paperscope_v2']} |")
lines += ['', 'These are node-ID-level checks against successfully visited nodes. A declared paper ID or malformed '
          'node ID can fail this check even when another node from that paper was visited. The visit-only retrieval '
          'tables use successful observations and do not count unvisited declared citations.', '']
lines += ['', 'Length-limited response counts by model: ' + '; '.join(
    f"{m}: {json.dumps(a['length_limited_by_model'],sort_keys=True)}" for m,a in audit_stats.items()) + '. '
    'A length finish reason means generation reached its output cap; it is not an HTTP/context overflow. '
    'For methods with complete item usage, the sum of per-item total_tokens is checked against the independent '
    'HTTP-audit usage sum. The exact integer sums and error bodies are retained in v2_statistics.json.', '']
lines += ['Python string-escape SyntaxWarning counts in evaluation logs: ' + '; '.join(
    f"{m}={a['syntax_warning_count']}" for m,a in audit_stats.items() if a['syntax_warning_count']) +
    '. These warnings arise while executing generated table Python; they did not abort evaluation. '
    'The benchmark artifacts preserve the resulting answers and scores.', ''] if any(a['syntax_warning_count'] for a in audit_stats.values()) else []
lines += ['','## Live Stage-2 survey synthesis','']
verification_path=OUT/'survey_v2/demo_verification.json'
if verification_path.exists():
    v=json.loads(verification_path.read_text()); stage2=v['stage2']; c=v['claim_verification']
    text=(OUT/'survey_v2/demo_survey.md').read_text()
    audit=[json.loads(l) for l in (OUT/'http_survey_v2.jsonl').read_text().splitlines()]
    stage2_requests=[a for a in audit if a.get('url','').startswith('http://127.0.0.1:24530/') and a.get('max_tokens')==4096]
    stats['survey']=dict(verification=v,stage2_http=stage2_requests,markdown_characters=len(text))
    inspection_path=OUT/'survey_v2/manual_inspection.json'
    if inspection_path.exists():
        inspection=json.loads(inspection_path.read_text())
        stats['survey']['manual_inspection']=inspection
        lines += ['**Manual inspection: synthesis quality failed.** '+inspection['assessment'],'',
                  '```json',json.dumps(inspection,indent=2),'```','']
    lines += [f"Stage 1 passed: **{v['stage1']['passed']}**. Stage 2 mode: `{stage2['mode']}` at `{stage2['base_url']}` "
              f"using `{stage2['model']}`. Overall verification: **{c['status']}**. No local fallback was requested.", '',
              '```json',json.dumps(dict(stage2=stage2,stage2_http=stage2_requests,claim_verification=c),indent=2),'```','',
              'The generated text must also be inspected for comparative prose: the automated verifier is a lexical '
              'grounding check and does not independently establish scientific entailment. Full artifacts: '
              '[survey markdown](survey_v2/demo_survey.md), [verification](survey_v2/demo_verification.json), '
              '[evidence and traces](survey_v2/demo_evidence_cards.json).']
else: lines.append('Survey outputs unavailable; consult survey_v2.log and http_survey_v2.jsonl for exact diagnostics.')
lines += ['','## Key findings','']
for init in ['clean','exploratory']:
    ours=f'ours_grpo_{init}'
    if ours not in results: continue
    s=results[ours]['datasets']['sciroute_v2']['summary']
    comparisons=[]
    for other in [f'b4_matched_{init}',f'b5_{init}']:
        pair=stats['paired'].get(ours+' minus '+other)
        if pair:
            comparisons.append(f"versus {other}, accuracy difference {cif(pair['acc'])}, "
                               f"latency difference {cif(pair['latency_sec'])} seconds, "
                               f"and token difference {cif(pair['total_tokens'])}")
    lines += [f"**{init.capitalize()} init:** Ours SciRoute v2 accuracy is {s['accuracy']:.4f}; "+'; '.join(comparisons)+'.','']
if 'b1_fulltext' in results and 'b3' in results:
    dual=results['b1_fulltext']['datasets']['sciroute_dual_visual_v2']['summary']
    vision=results['b3']['datasets']['sciroute_vision_mandatory_v2']['summary']
    lines += [f"**Baseline strength:** B1_fulltext obtains {dual['accuracy']:.4f} dual-visual accuracy with "
              f"{dual['avg_vlm_calls']:.4f} VLM calls/question. B3 obtains {vision['accuracy']:.4f} on the "
              f"vision encoding controls with {vision['avg_vlm_calls']:.4f} calls/question. "
              'Routing conclusions must therefore separate flat full-text access, explicit visual controls, and '
              'the broader SciRoute mixture. Vision encoding controls are not a broad measure of research reasoning.','']
if 'ours_grpo_clean' in results and 'ours_no_edges_clean' in results:
    a=results['ours_grpo_clean']['datasets']['sciroute_v2']['summary']['accuracy']
    b=results['ours_no_edges_clean']['datasets']['sciroute_v2']['summary']['accuracy']
    lines += [f'**Edges ablation:** Clean Ours scores {a:.4f} versus {b:.4f} without structural edges '
              f'(descriptive accuracy difference {a-b:+.4f}); the same checkpoint and server were used.','']
if results:
    ps=max((p['datasets']['paperscope_v2']['summary']['paper_recall'],m) for m,p in results.items())
    lines += [f'**OOD limits:** The highest leak-free PaperScope recall in the observed matrix is {ps[0]:.4f} '
              f'({ps[1]}). This title-only retrieval setting remains difficult. M3SciQA open-answer F1 and '
              'exact-match accuracy use different denominators and should not be interpreted as one accuracy scale.','']
if verification_path.exists():
    lines += ['**Survey outcome:** Live transport and context budgeting succeeded, but the generated survey failed '
              'verification and manual comparative-prose inspection. No deterministic or local fallback replaced it. '
              'Missing inline citation failures do not by themselves prove that the transcribed numerical values are false.','']
lines += ['','## Integrity, cleanup, and reproducibility','']
for filename in ['final_integrity.json','dataset_audit.json']:
    if (OUT/filename).exists(): lines += [f'`{filename}`:','```json',(OUT/filename).read_text(),'```','']
if (OUT/'final_gpu2.txt').exists(): lines += ['Final GPU 2 state:','```text',(OUT/'final_gpu2.txt').read_text(),'```','']
lines += ['Execution commands and lifecycle checks are recorded in [execution_events.jsonl](execution_events.jsonl). '
          'Per-model vLLM logs, per-method logs, and HTTP audit JSONL files are in the same directory. '
          'The orchestration and audit wrappers do not modify the evaluation harness or survey implementation. '
          'An inherited orphan engine on GPU 2 (engine PID 333326, worker PID 333936, no API listener, '
          'CUDA_VISIBLE_DEVICES=2) was terminated before starting; evidence is in preexisting_gpu2_orphan.json.','',
          'The outer execution wrapper reached its 3,600-second timeout while the original container orchestrator '
          '(PID 850161) continued. That existing process was monitored without being killed or restarted; no completed '
          'benchmark was rerun. The lifecycle log establishes the actual checkpoint sequence.','',
          'A final SHA-256 manifest for new evaluation, survey, summary, audit, and orchestration artifacts is '
          '[final_outputs_sha256.json](final_outputs_sha256.json). Runtime cache and bytecode files are excluded.','',
          'Reproduce summary only: `python3 results/v2/build_summary.py`. '
          'Re-run read-only integrity and dataset audits inside the container: '
          "`sg docker -c 'docker exec -e CUDA_VISIBLE_DEVICES=2 scigraph-rl-train "
          "bash /workspace/results/v2/verify_step2a.sh'`. Full verification output is in "
          '[final_verification.log](final_verification.log).','']
(OUT/'v2_statistics.json').write_text(json.dumps(stats,indent=2))
(OUT/'v2_eval_summary.md').write_text('\n'.join(lines))
print(f'Wrote {len(results)}/11 methods to {OUT}/v2_eval_summary.md')
