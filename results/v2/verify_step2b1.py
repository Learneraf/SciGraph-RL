"""Read-only run audit. Use --training-only before merge/evaluation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import subprocess

ROOT = Path('/workspace')
OUT = ROOT / 'results/v2'
RUN = 'grpo_ours_exploratory_s101'
MERGED = ROOT / 'checkpoints/qwen2.5-7b-grpo-ours-exploratory-s101-merged'


def training():
    env = dict(line.split('=', 1) for line in (OUT / 'step2b1_train_env.txt').read_text().splitlines())
    expected_env = dict(REWARD_MODE='ours', MODEL_PATH='/workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged',
        EXPERIMENT_NAME=RUN, SEED='101', VAL_BEFORE_TRAIN='True', TEST_FREQ='12',
        N_GPUS='1', TP_SIZE='1', CUDA_VISIBLE_DEVICES='2', LORA_RANK='24', LORA_ALPHA='48',
        ROLLOUT_N='4', TRAIN_BATCH_SIZE='8', LR='1.5e-5', KL_COEF='0.01',
        MAX_PROMPT_LEN='1536', MAX_RESPONSE_LEN='4096', MAX_MODEL_LEN='6144', MAX_TURNS='7',
        TOTAL_STEPS='36', SAVE_FREQ='36')
    assert all(env.get(k) == v for k, v in expected_env.items())
    process = json.loads((OUT / 'step2b1_training_process.json').read_text())
    assert process['gpu_environment'] == dict(CUDA_VISIBLE_DEVICES='2', MACA_VISIBLE_DEVICES=None,
                                              N_GPUS='1', TP_SIZE='1')
    assert 'data.seed=101' in process['argv']
    assert 'actor_rollout_ref.actor.data_loader_seed=101' in process['argv']
    log = (OUT / 'logs/ours_exploratory_s101.log').read_text()
    raw = OUT / 'logs/ours_exploratory_s101_taskrunner.log'
    if raw.exists():
        log += '\n' + raw.read_text()
    log = re.sub(r'\x1b\[[0-9;]*m', '', log)
    metrics = {}
    for line in log.splitlines():
        m = re.search(r'\bstep:(\d+) - (.*)', line)
        if not m:
            continue
        values = {}
        for part in m[2].split(' - '):
            key, sep, val = part.partition(':')
            if sep:
                try:
                    values[key] = float(val)
                except ValueError:
                    pass
        metrics.setdefault(int(m[1]), {}).update(values)
    train = {step: m for step, m in metrics.items() if 'actor/kl_loss' in m}
    assert sorted(train) == list(range(1, 37)), sorted(train)
    assert all(math.isfinite(v) for m in train.values() for v in m.values())
    curve = {step: {k: v for k, v in metrics.get(step, {}).items() if k.startswith('val')}
             for step in [0, 12, 24, 36]}
    assert 'Initial validation metrics:' in log
    assert all(curve[step] for step in [12, 24, 36]), curve
    # Initial validation uses pprint, which Ray may wrap/deduplicate instead of
    # emitting a single step:0 line. Saved rollouts retain every raw metric.
    rollout_curve = {}
    for step in [0, 12, 24, 36]:
        rows = [json.loads(line) for line in
                (OUT / ('validation_' + RUN) / f'{step}.jsonl').read_text().splitlines()]
        rollout_curve[step] = {key: sum(float(r[key]) for r in rows) / len(rows)
                               for key in ['score', 'acc', 'r_evid', 'evid_f1_valid',
                                           'total_cost', 'vlm_calls', 'format_valid',
                                           'missing_trace_count']}
        if not curve[step]:
            curve[step] = {'val-rollout/' + k + '/mean': v for k, v in rollout_curve[step].items()}
    summaries = {}
    for key in ['actor/kl_loss', 'actor/ppo_kl', 'actor/grad_norm', 'actor/loss',
                'actor/entropy', 'critic/score/mean', 'response/aborted_ratio',
                'response_length/clip_ratio', 'actor/perf/max_memory_allocated_gb',
                'actor/perf/max_memory_reserved_gb', 'timing_s/step']:
        seq = [m[key] for m in train.values() if key in m]
        if seq:
            summaries[key] = dict(first=seq[0], last=seq[-1], min=min(seq), max=max(seq),
                                  mean=sum(seq) / len(seq))
    # Preserve raw KL values and a conservative diagnostic; never alter training.
    summaries['kl_explosion_detected'] = summaries['actor/kl_loss']['max'] >= 1.0
    rollout_audit = {}
    for dirname, expected_steps, expected_n in [
        ('rollouts_' + RUN, range(1, 37), 32),
        ('validation_' + RUN, [0, 12, 24, 36], 20),
    ]:
        per_step = {}
        for step in expected_steps:
            rows = [json.loads(line) for line in (OUT / dirname / f'{step}.jsonl').read_text().splitlines()]
            assert len(rows) == expected_n, (dirname, step, len(rows))
            assert all('missing_trace_count' in r for r in rows)
            missing = [r for r in rows if r['missing_trace_count']]
            # veRL's decoded rollout embeds actual observations in tool_response.
            # A generated tool_call alone does not establish tool execution.
            executed = [r for r in rows if '<tool_response>' in r['output']]
            exec_missing = [r for r in missing if '<tool_response>' in r['output']]
            per_step[step] = dict(n=len(rows), executed_tool_rollouts=len(executed),
                                  missing_trace_count=len(missing), exec_missing_trace=len(exec_missing),
                                  missing_trace_without_tool_response=len(missing) - len(exec_missing))
        rollout_audit[dirname] = per_step
    exec_missing = sum(r['exec_missing_trace'] for d in rollout_audit.values() for r in d.values())
    rollout_totals = {name: {key: sum(row[key] for row in steps.values())
                            for key in ['n', 'executed_tool_rollouts', 'missing_trace_count',
                                        'exec_missing_trace', 'missing_trace_without_tool_response']}
                      for name, steps in rollout_audit.items()}
    report = dict(training_steps=36, validation_curve=curve, validation_rollout_curve=rollout_curve,
                  stability=summaries,
                  requested_hyperparameters_verified=True,
                  rollout_audit=rollout_audit, rollout_totals=rollout_totals,
                  exec_missing_trace=exec_missing,
                  exec_missing_trace_definition='missing_trace_count>0 with an actual <tool_response> in decoded rollout',
                  actor_dir=str(ROOT / 'checkpoints/verl' / RUN / 'global_step_36/actor'))
    assert Path(report['actor_dir']).is_dir()
    (OUT / 'step2b1_training_verification.json').write_text(json.dumps(report, indent=2))
    assert not summaries['kl_explosion_detected'], summaries
    assert exec_missing == 0, exec_missing
    return report


def integrity():
    initial = json.loads((OUT / 'step2b1_initial_integrity.json').read_text())
    mismatches = {}
    for p, want in initial['protected_files'].items():
        actual = hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
        if actual != want:
            mismatches[p] = dict(expected=want, actual=actual)
    frozen = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == want
              for p, want in initial['frozen'].items()}
    external = {p: v for p, v in mismatches.items() if p == 'results/logs/dryrun_p3_vram.log'}
    unexplained = {p: v for p, v in mismatches.items() if p not in external}
    result = dict(frozen=frozen, protected_file_count=len(initial['protected_files']),
                  preexisting_monitor_external_writes=external, unexplained_changes=unexplained)
    (OUT / 'step2b1_final_integrity.json').write_text(json.dumps(result, indent=2))
    assert all(frozen.values()) and not unexplained, result
    return result


def final():
    report = training()
    result = json.loads((OUT / 'eval_ours_grpo_exploratory_s101_v2.json').read_text())
    expected = dict(sciroute_v2=69, sciroute_dual_visual_v2=19,
                    sciroute_vision_mandatory_v2=17, m3sciqa=50, paperscope_v2=40)
    assert result['method'] == 'ours_grpo'
    assert result['provenance']['checkpoint_path'] == str(MERGED)
    assert result['provenance']['max_turns'] == 7 and result['provenance']['workers'] == 4
    assert set(result['datasets']) == set(expected)
    assert {d: len(r['predictions']) for d, r in result['datasets'].items()} == expected
    mapping = {
        'sciroute_v2': ('sciroute_graph.json', 'sciroute_test_v2.jsonl'),
        'sciroute_dual_visual_v2': ('sciroute_graph.json', 'sciroute_test_dual_visual_v2.jsonl'),
        'sciroute_vision_mandatory_v2': ('sciroute_graph.json', 'sciroute_test_vision_mandatory_v2.jsonl'),
        'm3sciqa': ('ood_m3sciqa_graph.json', 'ood_m3sciqa_test.jsonl'),
        'paperscope_v2': ('ood_paperscope_graph_v2.json', 'ood_paperscope_test_v2.jsonl'),
    }
    for key, want in result['provenance']['dataset_sha256'].items():
        d, kind = key.split(':')
        p = ROOT / 'data/processed' / mapping[d][kind == 'test']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == want, key
    merge_log = (OUT / 'logs/merge_ours_exploratory_s101.log').read_text()
    assert 'Verified non-zero RL weight diffs:' in merge_log
    with socket.socket() as sock:
        free = sock.connect_ex(('127.0.0.1', 24535)) != 0
    gpu = subprocess.run(['/opt/mxdriver/bin/mx-smi', '-i', '2'], capture_output=True, text=True, check=True)
    (OUT / 'step2b1_final_gpu2.txt').write_text(gpu.stdout + gpu.stderr)
    assert free and 'no process found' in gpu.stdout
    assert re.search(r'\b0%\s+Disabled', gpu.stdout), gpu.stdout
    report.update(evaluation={d: r['summary'] for d, r in result['datasets'].items()},
                  evaluation_prediction_counts=expected, integrity=integrity(),
                  merged_checkpoint=str(MERGED), nonzero_weight_diff_verified=True,
                  port_24535_free=free, gpu2_idle=True)
    (OUT / 'step2b1_verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'rollout_audit'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    if args.training_only:
        r = training()
        print(json.dumps({k: v for k, v in r.items() if k != 'rollout_audit'}, indent=2))
    else:
        final()
