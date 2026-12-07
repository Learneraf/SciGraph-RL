"""Reproducible all-page VisRAG evaluation, resumable from actual per-item traces.

Run inside scigraph-rl-train with CUDA_VISIBLE_DEVICES=1 and the isolated
transformers 4.40.2 dependencies first on PYTHONPATH. Generation uses only the
existing read-only chat API. No service lifecycle operations are performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scigraph_rl.baselines.visrag import (VisRAGRetriever, VisRAGGenerator, sha256,
                                         rank_pages, paper_recall, MODEL_ID, QUERY_INSTRUCTION, GEN_PROMPT)
from scigraph_rl.reward.answer_verifier import verify_answer

DATASETS = {'sciroute_v2':'sciroute_test_v2.jsonl',
            'sciroute_dual_visual_v2':'sciroute_test_dual_visual_v2.jsonl',
            'sciroute_vision_mandatory_v2':'sciroute_test_vision_mandatory_v2.jsonl'}


def bootstrap(rows, field):
    from scripts.plot_results import _bootstrap
    return _bootstrap(rows,field,iterations=10000)


def summarize(rows, expected_papers):
    fields=('acc','paper_recall_at_k','latency_sec','generation_latency_sec','query_encoding_latency_sec',
            'prompt_tokens','completion_tokens','total_tokens','pages_sent','vlm_calls')
    means={f:sum(r[f] for r in rows)/len(rows) for f in fields}
    return {'num_samples':len(rows),'accuracy':means['acc'],'paper_recall_at_k':means['paper_recall_at_k'],
            'evid_f1':None,'evid_recall':None,'evidence_metric_note':'N/A: whole PDF pages, no graph-node alignment',
            **{'avg_'+f:means[f] for f in fields if f not in ('acc','paper_recall_at_k')},
            'token_usage_complete':all(r['token_usage_complete'] for r in rows),
            'by_category':{cat:{'count':len(group),'accuracy':sum(r['acc'] for r in group)/len(group),
                               'paper_recall_at_k':sum(r['paper_recall_at_k'] for r in group)/len(group)}
                           for cat in sorted({r['category'] for r in rows})
                           for group in [[r for r in rows if r['category']==cat]]},
            'bootstrap':{'iterations':10000,'seed':42,'unit':'primary gold paper (first paper_ids entry)',
                         'observed_clusters':len({r['cluster'] for r in rows}),
                         'target_heldout_papers':len(expected_papers),
                         'note':'Single-cluster intervals unavailable; subsets use observed clusters only.',
                         'ci95':{f:bootstrap(rows,f) for f in fields}}}


def frozen_check(root):
    expected=json.loads((root/'results/v2/visrag_frozen_sha256.json').read_text())
    actual={p:sha256(root/p) for p in expected}
    if actual != expected: raise RuntimeError('Frozen file hash mismatch')
    return actual


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace'))
    p.add_argument('--revision',required=True)
    p.add_argument('--stage',choices=['all','encode','generate'],default='all')
    p.add_argument('--top-k',type=int,nargs='+',default=[3,5],choices=[3,5])
    p.add_argument('--base-url',default='http://127.0.0.1:24530/v1')
    args=p.parse_args();root=args.root;frozen=frozen_check(root)
    manifest_path=root/'data/processed/visrag_pages/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    assert manifest['covered_papers']==manifest['expected_papers']==40
    assert len(manifest['heldout_covered'])==9
    pages=[page for paper in manifest['papers'] for page in paper['pages']]
    for page in pages:
        if sha256(root/page['path'])!=page['sha256']: raise ValueError('Page changed')
    data={name:[json.loads(l) for l in (root/'data/processed'/file).read_text().splitlines() if l.strip()]
          for name,file in DATASETS.items()}
    ranking_path=root/'cache/visrag_query_rankings.json'
    ranking_signature={'revision':args.revision,'manifest_sha256':sha256(manifest_path),
                       'dataset_sha256':{name:sha256(root/'data/processed'/file) for name,file in DATASETS.items()},
                       'retriever_source_sha256':sha256(root/'src/scigraph_rl/baselines/visrag.py'),
                       'top_k':args.top_k}
    if args.stage=='all':
        # The encoding child exits completely before generation, including runtime CUDA allocations.
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--root',str(root),
                        '--revision',args.revision,'--stage','encode','--top-k',
                        *map(str,args.top_k)],check=True)
    if args.stage=='encode':
        retriever=VisRAGRetriever(args.revision)
        try:
            embeddings=retriever.encode_pages(root,pages,root/'cache/visrag_ret_embeddings.pt',sha256(manifest_path))
            jobs=[]
            for name,items in data.items():
                for item in items:
                    start=time.perf_counter(); query=retriever.encode_queries([item['question']])
                    encoding=time.perf_counter()-start
                    for k in args.top_k:
                        start=time.perf_counter();top=rank_pages(query,embeddings,pages,k)
                        jobs.append((name,k,item,top,encoding,time.perf_counter()-start))
        finally: retriever.close()
        ranking_path.write_text(json.dumps({'signature':ranking_signature,'jobs':jobs},indent=2)+'\n')
        return
    saved=json.loads(ranking_path.read_text())
    if saved['signature']!=ranking_signature: raise ValueError('Stale query ranking cache')
    jobs=saved['jobs']
    git_info=json.loads((root/'results/v2/visrag_git_provenance.json').read_text())
    gen=VisRAGGenerator(root,args.base_url)
    import importlib.metadata as md
    provenance={'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                'command':shlex.join([sys.executable,*sys.argv]),
                'git_commit':git_info['git_commit'],'git_dirty':git_info['git_dirty'],
                'git_provenance_sha256':sha256(root/'results/v2/visrag_git_provenance.json'),
                'encoder_process_isolation':'Encoding child exits before any live generation request.',
                'retriever':MODEL_ID,'retriever_revision':args.revision,
                'checkpoint_metadata_sha256':sha256(root/'results/v2/visrag_hf_metadata.json'),
                'official_weight_sha256':{f['rfilename']:f['lfs']['sha256'] for f in json.loads((root/'results/v2/visrag_hf_metadata.json').read_text())['siblings'] if 'lfs' in f},
                'pooling':'attention-mask cumulative position weighted mean; L2 normalized',
                'query_instruction':QUERY_INSTRUCTION,'generation_prompt':GEN_PROMPT,
                'model':gen.model,'base_url':args.base_url,'temperature':0,'seed':42,'max_tokens':512,
                'generation_workers':4,'python':platform.python_version(),
                'packages':{n:md.version(n) for n in ('torch','transformers','tokenizers','Pillow','PyMuPDF','timm')},
                'manifest_sha256':sha256(manifest_path),'corpus':{k:manifest[k] for k in
                    ('expected_papers','covered_papers','heldout_papers','heldout_covered','total_pages','render')},
                'dataset_sha256':{name:sha256(root/'data/processed'/file) for name,file in DATASETS.items()},
                'source_sha256':{f:sha256(root/f) for f in ('src/scigraph_rl/baselines/visrag.py',
                    'scripts/eval_visrag.py','scripts/prepare_visrag_corpus.py','scripts/plot_results.py',
                    'src/scigraph_rl/reward/answer_verifier.py')},'frozen_sha256':frozen,
                'query_reuse':'Each unique dataset question encoded once; its measured encoding latency reused for both K settings.',
                'latency_definition':'sum of measured stage wall times: query encoding + cosine ranking + page serialization + live HTTP generation; excludes offline corpus indexing and model loading',
                'comparison_caveats':['PDF images do not expose internal LaTeX graph node IDs.',
                    'Same generator VLM, external pretrained retriever; generator not original paper backbone.',
                    'Four concurrent workers, matching historical agents; measurements are from different live run times.']}
    signature_keys=('retriever_revision','manifest_sha256','dataset_sha256','source_sha256','generation_prompt','model','temperature','seed','max_tokens')
    run_signature=hashlib.sha256(json.dumps({k:provenance[k] for k in signature_keys},sort_keys=True).encode()).hexdigest()
    provenance['run_signature']=run_signature
    outputs={k:{'method':f'visrag_k{k}','model':gen.model,'top_k':k,'provenance':provenance,'datasets':{}} for k in args.top_k}
    traces=root/'results/v2/visrag_traces.jsonl'
    previous={}
    if traces.exists():
        for line in traces.read_text().splitlines():
            r=json.loads(line)
            if r.get('run_signature')!=run_signature:
                raise ValueError('Stale trace journal')
            previous[(r['dataset'],r['k'],r['sample_id'])]=r
    import concurrent.futures
    def run_job(job):
        name,k,item,top,encoding,ranking=job
        key=(name,k,item['sample_id']); r=previous.get(key)
        if r is None:
            start=time.perf_counter();result=gen.generate(item['question'],top); elapsed=time.perf_counter()-start
            r={**result,'sample_id':item['sample_id'],'category':item['category'],'question':item['question'],
               'gold_answer':item['answer'],'answer_type':item.get('answer_type','auto'),
               'gold_paper_ids':item['paper_ids'],'cluster':item['paper_ids'][0],
               'retrieved_pages':top,'paper_recall_at_k':paper_recall(top,item['paper_ids']),
               'evid_f1':None,'evid_recall':None,'query_encoding_latency_sec':encoding,
               'retrieval_latency_sec':ranking,'latency_sec':encoding+ranking+elapsed,
               'acc':verify_answer(result['pred_answer'],item['answer'],item.get('answer_type','auto')),
               'dataset':name,'k':k,'manifest_sha256':provenance['manifest_sha256'],'revision':args.revision,
               'timestamp_utc':datetime.now(timezone.utc).isoformat(),'run_signature':run_signature}
            r['_new_trace']=True
        assert r['retrieved_pages']==top and r['question']==item['question']
        return name,k,r
    records={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run_job,job) for job in jobs]):
            name,k,r=future.result()
            if r.pop('_new_trace',False):
                with traces.open('a') as f: f.write(json.dumps(r)+'\n');f.flush()
            records[(name,k,r['sample_id'])]=r
            print(f'{len(records)}/{len(jobs)} {name} k={k} {r["sample_id"]} acc={r["acc"]} tokens={r["total_tokens"]}',flush=True)
    for name,k,item,*_ in jobs:
        outputs[k]['datasets'].setdefault(name,{'predictions':[]})['predictions'].append(records[(name,k,item['sample_id'])])
    frozen_check(root)
    for k,out in outputs.items():
        for name,dataset in out['datasets'].items():
            dataset['summary']=summarize(dataset['predictions'],manifest['heldout_papers'])
        out['provenance']['embedding_cache_sha256']=sha256(root/'cache/visrag_ret_embeddings.pt')
        (root/f'results/v2/eval_visrag_k{k}_v2.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
