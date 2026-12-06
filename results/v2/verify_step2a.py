"""Read-only source/data validation; save audit results under results/v2."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import re
sys.path.insert(0, '/workspace/scripts')
from build_ood_eval_graphs import build_paperscope_graph_v2
from scigraph_rl.graph.store import SciHeteroGraph

ROOT=Path('/workspace')
OUT=ROOT/'results/v2'
initial=json.loads((OUT/'initial_integrity.json').read_text())
checks={kind:{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==want for name,want in values.items()}
        for kind,values in initial.items()}
with socket.socket() as sock: port_free=sock.connect_ex(('127.0.0.1',24535))!=0
gpu=subprocess.run(['/opt/mxdriver/bin/mx-smi','-i','2'],capture_output=True,text=True)
(OUT/'final_gpu2.txt').write_text(gpu.stdout+gpu.stderr)
process_rows=re.findall(r'^\|\s*2\s+\d+\s+.+$',gpu.stdout,re.MULTILINE)
util=re.search(r'(\d+)%\s+Disabled',gpu.stdout)
final=dict(checks=checks,port_24535_free=port_free,gpu2_process_rows=process_rows,
           gpu2_utilization_percent=int(util.group(1)) if util else None)
(OUT/'final_integrity.json').write_text(json.dumps(final,indent=2))
materialized=SciHeteroGraph.load_json(ROOT/'data/processed/ood_paperscope_graph_v2.json')
rebuilt=build_paperscope_graph_v2(ROOT/'data/benchmarks/paperscope/corpus_1.jsonl')
files=['sciroute_test_v2.jsonl','sciroute_test_dual_visual_v2.jsonl','sciroute_test_vision_mandatory_v2.jsonl',
       'ood_m3sciqa_test.jsonl','ood_paperscope_test_v2.jsonl']
audit=dict(paperscope_corpus_only_rebuild_equal=materialized.to_dict()==rebuilt.to_dict(),
           paperscope_corpus_papers=len(materialized.list_papers()),
           paperscope_questions_equal_frozen=(ROOT/'data/processed/ood_paperscope_test_v2.jsonl').read_bytes()==(ROOT/'data/processed/ood_paperscope_test.jsonl').read_bytes(),
           datasets={f:dict(sha256=hashlib.sha256((ROOT/'data/processed'/f).read_bytes()).hexdigest(),
                            samples=len((ROOT/'data/processed'/f).read_text().splitlines())) for f in files})
(OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(integrity=final,dataset_audit=audit),indent=2))
assert all(all(v.values()) for v in checks.values())
assert port_free
assert gpu.returncode==0 and not process_rows and util and int(util.group(1))==0
assert audit['paperscope_corpus_only_rebuild_equal'] and audit['paperscope_questions_equal_frozen']
assert audit['paperscope_corpus_papers']==500

expected={
    'b1':('.cache/modelscope/qwen2.5-7b-instruct','b1'),
    'b1_fulltext':('.cache/modelscope/qwen2.5-7b-instruct','b1_fulltext'),
    'b3':('.cache/modelscope/qwen2.5-7b-instruct','b3'),
    'b5_clean':('checkpoints/qwen2.5-7b-sft-clean-p3-merged','b5_clean'),
    'b4_matched_clean':('checkpoints/qwen2.5-7b-grpo-b4-matched-clean-merged','b4_matched'),
    'ours_grpo_clean':('checkpoints/qwen2.5-7b-grpo-ours-clean-merged','ours_grpo'),
    'ours_no_edges_clean':('checkpoints/qwen2.5-7b-grpo-ours-clean-merged','ours_no_edges'),
    'b5_exploratory':('checkpoints/qwen2.5-7b-sft-exp-p3-merged','b5_exploratory'),
    'b4_matched_exploratory':('checkpoints/qwen2.5-7b-grpo-b4-matched-exploratory-merged','b4_matched'),
    'ours_grpo_exploratory':('checkpoints/qwen2.5-7b-grpo-ours-exploratory-merged','ours_grpo'),
    'ours_g15_exploratory':('checkpoints/qwen2.5-7b-grpo-ours-g15-exploratory-merged','ours_g15'),
}
dataset_counts={'sciroute_v2':69,'sciroute_dual_visual_v2':19,'sciroute_vision_mandatory_v2':17,'m3sciqa':50,'paperscope_v2':40}
matrix={}
for name,(checkpoint,method) in expected.items():
    payload=json.loads((OUT/f'eval_{name}_v2.json').read_text())
    provenance=payload['provenance']
    assert provenance['checkpoint_path']==str(ROOT/checkpoint)
    assert payload['method']==method and provenance['model']=='policy'
    assert provenance['max_turns']==7 and provenance['workers']==4
    assert set(payload['datasets'])==set(dataset_counts)
    counts={d:len(r['predictions']) for d,r in payload['datasets'].items()}
    assert counts==dataset_counts
    for key,want in provenance['dataset_sha256'].items():
        dataset,kind=key.split(':')
        filename=(dict(zip(dataset_counts,files))[dataset] if kind=='test' else
                  {'m3sciqa':'ood_m3sciqa_graph.json','paperscope_v2':'ood_paperscope_graph_v2.json'}.get(dataset,'sciroute_graph.json'))
        assert hashlib.sha256((ROOT/'data/processed'/filename).read_bytes()).hexdigest()==want
    matrix[name]=dict(checkpoint_path=provenance['checkpoint_path'],method=method,counts=counts,
                      max_turns=7,workers=4,dataset_hashes_match=True)
events=[json.loads(l) for l in (OUT/'execution_events.jsonl').read_text().splitlines()]
lifecycle={k:sum(e['event']==k for e in events) for k in ['server_start','server_stop','server_ready','port_free_before_start','port_free_after_stop']}
assert all(v==8 for v in lifecycle.values()),lifecycle
assert all(e['CUDA_VISIBLE_DEVICES']=='2' and e['MACA_VISIBLE_DEVICES'] is None for e in events if e['event']=='server_start')
survey=[e for e in events if e['event']=='task_start' and e.get('label')=='survey_v2']
assert len(survey)==1 and '--stage2-local-fallback' not in survey[0]['command']
assert '--dry-run' not in survey[0]['command']
final['evaluation_matrix']=matrix
final['server_lifecycle']=lifecycle
final['survey_live_command_verified']=True
survey_metadata=json.loads((OUT/'survey_v2/demo_verification.json').read_text())
survey_requests=[json.loads(l) for l in (OUT/'http_survey_v2.jsonl').read_text().splitlines()]
stage2_requests=[r for r in survey_requests if r.get('max_tokens')==4096 and r['url']=='http://127.0.0.1:24530/v1/chat/completions']
assert len(stage2_requests)==1 and stage2_requests[0]['status_code']==200
assert survey_metadata['stage2']['mode']=='openai_compatible' and survey_metadata['stage2']['error'] is None
final['survey_live_http_200']=True
final['survey_verification_passed']=survey_metadata['claim_verification']['passed']
final['survey_stage2_usage']=stage2_requests[0]['usage']
(OUT/'final_integrity.json').write_text(json.dumps(final,indent=2))
print(json.dumps(dict(matrix_methods=len(matrix),prediction_count=sum(sum(x['counts'].values()) for x in matrix.values()),
                      server_lifecycle=lifecycle,survey_live_command_verified=True),indent=2))
