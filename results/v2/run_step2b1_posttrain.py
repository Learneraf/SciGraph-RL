"""Complete the GPU-2-only merge/evaluate/cleanup after the training process exits."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path('/workspace')
OUT = ROOT / 'results/v2'
os.chdir(ROOT)
os.environ['PATH'] = '/opt/conda/bin:' + os.environ['PATH']
os.environ.pop('MACA_VISIBLE_DEVICES', None)
os.environ.update(CUDA_VISIBLE_DEVICES='2', N_GPUS='1', TP_SIZE='1', PYTHONPATH='/workspace/src',
                  PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  XDG_CACHE_HOME=str(OUT / 'runtime_cache'),
                  VLLM_CACHE_ROOT=str(OUT / 'runtime_cache/vllm'),
                  TRITON_CACHE_DIR=str(OUT / 'runtime_cache/triton'),
                  TORCHINDUCTOR_CACHE_DIR=str(OUT / 'runtime_cache/torchinductor'))
MERGED = ROOT / 'checkpoints/qwen2.5-7b-grpo-ours-exploratory-s101-merged'
server = None


def event(name, **kwargs):
    row = dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=name, **kwargs)
    with (OUT / 'step2b1_execution_events.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def run(name, command):
    event('task_start', name=name, command=command, CUDA_VISIBLE_DEVICES='2',
          N_GPUS='1', TP_SIZE='1', MACA_VISIBLE_DEVICES=os.environ.get('MACA_VISIBLE_DEVICES'))
    with (OUT / 'logs' / f'{name}.log').open('x') as f:
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    event('task_complete', name=name, returncode=result.returncode)
    assert result.returncode == 0, name


def port_free():
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', 24535)) != 0


def stop():
    global server
    if server is None:
        return
    event('server_stop', pid=server.pid)
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        server.wait(timeout=45)
    except subprocess.TimeoutExpired:
        event('server_stop_escalation', pid=server.pid)
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=15)
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    server = None
    for _ in range(30):
        if port_free():
            break
        time.sleep(1)
    assert port_free()
    time.sleep(5)
    event('port_free_after_stop', port=24535)


def interrupted(signum, frame):
    raise SystemExit(f'received signal {signum}')


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)

try:
    event('waiting_for_training')
    rc_path = OUT / 'step2b1_train_exitcode.txt'
    while not rc_path.exists():
        time.sleep(5)
    assert rc_path.read_text().strip() == '0', 'Training failed; inspect training log'
    for p in Path('/tmp/ray/session_latest/logs').glob('worker-*.out'):
        text = p.read_text(errors='replace')
        if 'grpo_ours_exploratory_s101' in text and 'step:36 -' in text:
            (OUT / 'logs/ours_exploratory_s101_taskrunner.log').write_text(text)
            event('raw_taskrunner_log_preserved', source=str(p))
            break
    run('training_verification_ours_exploratory_s101',
        [sys.executable, str(OUT / 'verify_step2b1.py'), '--training-only'])
    # The only Ray runtime in this dedicated training container belongs to this run.
    run('ray_stop_ours_exploratory_s101', ['/opt/conda/bin/ray', 'stop', '--force'])
    time.sleep(5)
    assert not MERGED.exists(), MERGED
    run('merge_ours_exploratory_s101', [sys.executable, '-u', 'scripts/merge_verl_ckpt.py',
        '--actor-dir', '/workspace/checkpoints/verl/grpo_ours_exploratory_s101/global_step_36/actor',
        '--base-dir', '/workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged', '--target-dir', str(MERGED)])
    assert port_free(), 'Port 24535 is occupied; refusing to affect an unrelated service'
    command = ['/opt/conda/bin/vllm', 'serve', str(MERGED), '--host', '127.0.0.1', '--port', '24535',
        '--served-model-name', 'policy', '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
        '--max-model-len', '12288', '--gpu-memory-utilization', '0.85', '--enforce-eager',
        '--dtype', 'bfloat16', '--max-num-seqs', '8', '--max-num-batched-tokens', '12288']
    with (OUT / 'logs/server_ours_exploratory_s101.log').open('x') as f:
        server = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    event('server_start', pid=server.pid, command=command, CUDA_VISIBLE_DEVICES='2', N_GPUS='1',
          TP_SIZE='1', MACA_VISIBLE_DEVICES=os.environ.get('MACA_VISIBLE_DEVICES'))
    import requests
    for _ in range(600):
        assert server.poll() is None, 'vLLM server exited'
        try:
            response = requests.get('http://127.0.0.1:24535/v1/models', timeout=2)
            if response.status_code == 200:
                model = response.json()['data'][0]
                assert model['root'] == str(MERGED)
                event('server_ready', model=model)
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise TimeoutError('vLLM readiness timeout')
    assert not (OUT / 'eval_ours_grpo_exploratory_s101_v2.json').exists()
    run('eval_ours_exploratory_s101', [sys.executable, '-u', 'scripts/eval_benchmarks.py',
        '--method', 'ours_grpo', '--datasets',
        'sciroute_v2,sciroute_dual_visual_v2,sciroute_vision_mandatory_v2,m3sciqa,paperscope_v2',
        '--max-turns', '7', '--workers', '4', '--vlm-url', 'http://127.0.0.1:24530/v1',
        '--base-url', 'http://127.0.0.1:24535/v1', '--model', 'policy',
        '--checkpoint-path', str(MERGED),
        '--vlm-cache', str(OUT / 'vlm_cache_ours_exploratory_s101.jsonl'),
        '--out-path', str(OUT / 'eval_ours_grpo_exploratory_s101_v2.json')])
    stop()
    run('final_verification_ours_exploratory_s101', [sys.executable, str(OUT / 'verify_step2b1.py')])
    event('all_tasks_finished')
finally:
    stop()
