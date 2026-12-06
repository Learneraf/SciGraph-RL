"""Small CPU-only status summary for the long-running experiment."""
from pathlib import Path
import json
import re

root = Path(__file__).resolve().parent
p = root / 'logs/ours_exploratory_s101.log'
text = re.sub(r'\x1b\[[0-9;]*m', '', p.read_text())
raw = root / 'logs/ours_exploratory_s101_taskrunner.log'
if raw.exists():
    text += '\n' + raw.read_text()
steps = []
for line in text.splitlines():
    m = re.search(r'\bstep:(\d+) - (.*)', line)
    if m:
        values = {}
        for part in m[2].split(' - '):
            k, sep, v = part.partition(':')
            if sep:
                try:
                    values[k] = float(v)
                except ValueError:
                    pass
        steps.append((int(m[1]), values))
training = sorted({s: m for s, m in steps if 'actor/kl_loss' in m}.items())
validation = [(s, {k: v for k, v in m.items() if k.startswith('val')}) for s, m in steps
              if any(k.startswith('val') for k in m)]
last = training[-1] if training else None
out = dict(completed_steps=[s for s, _ in training], validation_steps=[s for s, _ in validation],
           last_metrics=({k: last[1].get(k) for k in ['actor/kl_loss', 'actor/grad_norm',
               'critic/score/mean', 'response/aborted_ratio', 'timing_s/step']} if last else {}),
           max_kl=max((m['actor/kl_loss'] for _, m in training), default=None),
           train_exitcode=(root / 'step2b1_train_exitcode.txt').read_text().strip()
             if (root / 'step2b1_train_exitcode.txt').exists() else None)
out['validation_rollout_steps'] = sorted(int(p.stem) for p in
    (root / 'validation_grpo_ours_exploratory_s101').glob('*.jsonl'))
out['recent_log'] = [line[:400] for line in text.splitlines()[-3:]]
ep = root / 'step2b1_execution_events.jsonl'
if ep.exists():
    out['pipeline_events'] = [json.loads(x) for x in ep.read_text().splitlines()][-2:]
out['completed_steps'] = max(out['completed_steps'], default=0)
out['validation_steps'] = sorted(set(out['validation_steps']))
out.pop('recent_log')
print(json.dumps(out))
