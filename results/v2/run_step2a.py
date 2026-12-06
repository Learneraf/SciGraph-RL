"""GPU-2-only benchmark orchestration; all artifacts stay in results/v2."""
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import requests

ROOT = Path('/workspace')
OUT = ROOT / 'results/v2'
os.chdir(ROOT)
os.environ['PATH'] = '/opt/conda/bin:' + os.environ['PATH']
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ.pop('MACA_VISIBLE_DEVICES', None)
os.environ['PYTHONPATH'] = str(ROOT / 'src')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key, value in {'XDG_CACHE_HOME': 'runtime_cache', 'VLLM_CACHE_ROOT': 'runtime_cache/vllm',
                   'TRITON_CACHE_DIR': 'runtime_cache/triton', 'TORCHINDUCTOR_CACHE_DIR': 'runtime_cache/torchinductor'}.items():
    os.environ[key] = str(OUT / value)
DATASETS = 'sciroute_v2,sciroute_dual_visual_v2,sciroute_vision_mandatory_v2,m3sciqa,paperscope_v2'
GROUPS = [
    ('.cache/modelscope/qwen2.5-7b-instruct', [('b1','b1'),('b1_fulltext','b1_fulltext'),('b3','b3')]),
    ('checkpoints/qwen2.5-7b-sft-clean-p3-merged', [('b5_clean','b5_clean')]),
    ('checkpoints/qwen2.5-7b-grpo-b4-matched-clean-merged', [('b4_matched','b4_matched_clean')]),
    ('checkpoints/qwen2.5-7b-grpo-ours-clean-merged', [('ours_grpo','ours_grpo_clean'),('ours_no_edges','ours_no_edges_clean')]),
    ('checkpoints/qwen2.5-7b-sft-exp-p3-merged', [('b5_exploratory','b5_exploratory')]),
    ('checkpoints/qwen2.5-7b-grpo-b4-matched-exploratory-merged', [('b4_matched','b4_matched_exploratory')]),
    ('checkpoints/qwen2.5-7b-grpo-ours-exploratory-merged', [('ours_grpo','ours_grpo_exploratory')]),
    ('checkpoints/qwen2.5-7b-grpo-ours-g15-exploratory-merged', [('ours_g15','ours_g15_exploratory')]),
]
events = OUT / 'execution_events.jsonl'
def event(kind, **data):
    row = dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), event=kind, **data)
    with events.open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)

def free():
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1',24535)) != 0

def integrity():
    initial = json.loads((OUT/'initial_integrity.json').read_text())
    checks = {kind:{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==want for name,want in values.items()}
              for kind,values in initial.items()}
    assert all(all(x.values()) for x in checks.values()), checks
    return checks

server = None
def stop():
    global server
    if server is None: return
    event('server_stop', pid=server.pid)
    try: os.killpg(server.pid,signal.SIGTERM)
    except ProcessLookupError: pass
    try: server.wait(timeout=45)
    except subprocess.TimeoutExpired:
        event('server_stop_escalation',pid=server.pid)
        os.killpg(server.pid,signal.SIGKILL)
        server.wait(timeout=15)
    # Descendants are part of the process group even after the API exits.
    try: os.killpg(server.pid,signal.SIGTERM)
    except ProcessLookupError: pass
    for _ in range(30):
        if free(): break
        time.sleep(1)
    assert free(), 'Port 24535 still occupied after owned server stop'
    event('port_free_after_stop', port=24535)
    server = None
    time.sleep(5)

def terminate(signum, frame):
    raise SystemExit(f'received signal {signum}')
signal.signal(signal.SIGTERM,terminate)
signal.signal(signal.SIGINT,terminate)

def run(label, script, args):
    env = os.environ.copy()
    env['HTTP_AUDIT_PATH'] = str(OUT/f'http_{label}.jsonl')
    cmd = [sys.executable,'-u',str(OUT/'http_audit_runner.py'),str(ROOT/script),*args]
    event('task_start', label=label, command=cmd)
    with (OUT/f'{label}.log').open('x') as f:
        result = subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    event('task_complete',label=label,returncode=result.returncode)
    return result.returncode

try:
    event('initial_integrity',checks=integrity())
    for checkpoint, methods in GROUPS:
        assert free(), 'Port 24535 must be free before each model'
        event('port_free_before_start',port=24535,checkpoint=checkpoint)
        checkpoint = str(ROOT/checkpoint)
        label = methods[0][1]
        cmd = ['/opt/conda/bin/vllm','serve',checkpoint,'--host','127.0.0.1','--port','24535',
               '--served-model-name','policy','--enable-auto-tool-choice','--tool-call-parser','hermes',
               '--max-model-len','12288','--gpu-memory-utilization','0.85','--enforce-eager','--dtype','bfloat16',
               '--max-num-seqs','8','--max-num-batched-tokens','12288']
        with (OUT/f'server_{label}.log').open('x') as f:
            server = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        event('server_start',pid=server.pid,checkpoint=checkpoint,command=cmd,
              CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],MACA_VISIBLE_DEVICES=os.environ.get('MACA_VISIBLE_DEVICES'))
        for _ in range(600):
            if server.poll() is not None: raise RuntimeError(f'server exited {server.returncode}: {label}')
            try:
                response = requests.get('http://127.0.0.1:24535/v1/models',timeout=2)
                if response.status_code == 200:
                    data=response.json()['data'][0]
                    assert data['root']==checkpoint, data
                    event('server_ready',model=data)
                    break
            except requests.RequestException: pass
            time.sleep(2)
        else: raise TimeoutError(f'server readiness timeout: {label}')
        for method,name in methods:
            target=OUT/f'eval_{name}_v2.json'
            assert not target.exists(), f'refuse to overwrite {target}'
            rc=run(name,'scripts/eval_benchmarks.py',[
                '--method',method,'--datasets',DATASETS,'--max-turns','7','--workers','4',
                '--vlm-url','http://127.0.0.1:24530/v1','--base-url','http://127.0.0.1:24535/v1',
                '--model','policy','--checkpoint-path',checkpoint,
                '--vlm-cache',str(OUT/f'vlm_cache_{name}.jsonl'),'--out-path',str(target)])
            if rc: event('evaluation_failed',label=name)
        if label=='ours_grpo_clean':
            run('survey_v2','scripts/run_survey_demo.py',[
                '--base-url','http://127.0.0.1:24535/v1','--model','policy',
                '--stage2-base-url','http://127.0.0.1:24530/v1','--stage2-model','Qwen2.5-VL-7B-Instruct',
                '--vlm-url','http://127.0.0.1:24530/v1','--vlm-cache',str(OUT/'vlm_cache_survey.jsonl'),
                '--max-turns','7','--out-dir',str(OUT/'survey_v2')])
        stop()
    event('all_tasks_finished')
finally:
    stop()
    checks=integrity()
    gpu=subprocess.run(['/opt/mxdriver/bin/mx-smi','-i','2'],capture_output=True,text=True)
    (OUT/'final_gpu2.txt').write_text(gpu.stdout+gpu.stderr)
    (OUT/'final_integrity.json').write_text(json.dumps(dict(checks=checks,port_24535_free=free()),indent=2))
    event('final_checks',checks=checks,port_24535_free=free())
