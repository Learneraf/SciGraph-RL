#!/usr/bin/env bash
# Run from the host; all model/app processes run in scigraph-rl-train.
set -euo pipefail
CONTAINER=scigraph-rl-train
if [[ "${1:-}" != --inside ]]; then
  command -v docker >/dev/null || { echo 'docker is required on the host.' >&2; exit 1; }
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" == true ]] || { echo "$CONTAINER must already be running." >&2; exit 1; }
  exec docker exec -i \
    -e POLICY_CKPT="${POLICY_CKPT:-/workspace/checkpoints/qwen2.5-7b-grpo-ours-clean-merged}" \
    -e DEMO_PORT="${DEMO_PORT:-8501}" \
    "$CONTAINER" bash /workspace/demo/start_demo.sh --inside "${1:-start}"
fi
shift
ACTION="${1:-start}"
export PATH="/opt/conda/bin:$PATH"
export PYTHONPATH="/workspace/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
RUNTIME=/workspace/demo/.runtime
mkdir -p "$RUNTIME"
POLICY_CKPT="${POLICY_CKPT:-/workspace/checkpoints/qwen2.5-7b-grpo-ours-clean-merged}"
# Translate host checkpoint paths to the existing /workspace bind mount.
POLICY_CKPT="${POLICY_CKPT/#\/home\/metax\/agent\//\/workspace/}"
DEMO_PORT="${DEMO_PORT:-8501}"
probe() { python - "$1" <<'PY'
import sys,urllib.request
try:
 with urllib.request.urlopen(sys.argv[1],timeout=2) as r:
  print(r.read().decode())
except Exception as e:
 print(str(e),file=sys.stderr);sys.exit(1)
PY
}
stop_owned() {
  local service="$1" expected="$2" pid
  [[ -f "$RUNTIME/$service.pid" ]] || return 0
  read -r pid < "$RUNTIME/$service.pid"
  if [[ "$pid" =~ ^[0-9]+$ && -f "/proc/$pid/cmdline" ]] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq -- "$expected"; then
    kill "$pid" 2>/dev/null || true
    echo "Stopped demo-owned $service PID $pid"
  fi
  rm -f "$RUNTIME/$service.pid"
}
if [[ "$ACTION" == status ]]; then
  echo 'Policy :24535'; probe http://127.0.0.1:24535/v1/models || true
  echo 'Read-only VLM :24530'; probe http://127.0.0.1:24530/v1/models || true
  echo "App :$DEMO_PORT"; probe "http://127.0.0.1:$DEMO_PORT/api/health" || true
  exit 0
fi
if [[ "$ACTION" == stop ]]; then
  stop_owned server /workspace/demo/server.py
  stop_owned policy 'vllm serve'
  exit 0
fi
[[ "$ACTION" == start ]] || { echo 'Usage: demo/start_demo.sh [start|status|stop]' >&2; exit 1; }
if probe "http://127.0.0.1:$DEMO_PORT/api/health" >/dev/null 2>&1; then
  echo "Existing demo is serving on :$DEMO_PORT. Use demo/start_demo.sh status."
  exit 0
fi
# GPU 0 and GPU 4 are never configured, started, stopped, or otherwise managed here.
if ! probe http://127.0.0.1:24530/v1/models >/dev/null; then
  echo 'VLM :24530 is offline. Start it through its owner; this launcher only makes read-only client calls.' >&2
fi
python - <<'PY'
import importlib.util
if importlib.util.find_spec('fitz') is None:
 print('PyMuPDF is unavailable in this container Python: PDF uploads/rendering will show a clear error; LaTeX QA remains available.')
PY
OWN_POLICY=''
cleanup() {
  if [[ -n "${APP_PID:-}" ]]; then
    kill "$APP_PID" 2>/dev/null || true
    wait "$APP_PID" 2>/dev/null || true
    rm -f "$RUNTIME/server.pid"
  fi
  if [[ -n "$OWN_POLICY" ]]; then
    kill "$OWN_POLICY" 2>/dev/null || true
    wait "$OWN_POLICY" 2>/dev/null || true
    rm -f "$RUNTIME/policy.pid"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if probe http://127.0.0.1:24535/v1/models >/dev/null 2>&1; then
  echo 'Reusing policy at :24535. Verify its checkpoint with the service owner; /models identifies the served alias only.'
else
  [[ -f "$POLICY_CKPT/config.json" ]] || { echo "Checkpoint not found: $POLICY_CKPT" >&2; exit 1; }
  # Exact serving flags from results/v2/eval_one_ckpt_v2.sh; only GPU 2 is visible.
  env -u MACA_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES=2 vllm serve "$POLICY_CKPT" \
    --host 127.0.0.1 --port 24535 \
    --served-model-name policy \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --max-model-len 12288 \
    --gpu-memory-utilization 0.85 \
    --enforce-eager --dtype bfloat16 \
    --max-num-seqs 8 --max-num-batched-tokens 12288 \
    > "$RUNTIME/policy.log" 2>&1 &
  OWN_POLICY=$!
  echo "$OWN_POLICY" > "$RUNTIME/policy.pid"
  for ((i=1; i<=90; i++)); do
    if probe http://127.0.0.1:24535/v1/models >/dev/null 2>&1; then break; fi
    kill -0 "$OWN_POLICY" 2>/dev/null || { tail -n 40 "$RUNTIME/policy.log"; exit 1; }
    sleep 2
  done
  probe http://127.0.0.1:24535/v1/models >/dev/null
fi
python -u /workspace/demo/server.py --host 0.0.0.0 --port "$DEMO_PORT" \
  --policy-url http://127.0.0.1:24535/v1 --policy-model policy \
  --vlm-url http://127.0.0.1:24530/v1 --vlm-model Qwen2.5-VL-7B-Instruct &
APP_PID=$!
echo "$APP_PID" > "$RUNTIME/server.pid"
echo "Open http://127.0.0.1:$DEMO_PORT — Ctrl-C stops this app and only the policy started by this launcher."
wait "$APP_PID"
