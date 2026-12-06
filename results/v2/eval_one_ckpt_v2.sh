#!/usr/bin/env bash
set -euo pipefail

CKPT_PATH="$1"
METHOD="$2"
OUT_JSON="$3"
VLM_CACHE="$4"
SRV_LOG="$5"

export PATH="/opt/conda/bin:${PATH}"
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"
unset MACA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=2

vllm serve "${CKPT_PATH}" \
  --host 127.0.0.1 --port 24535 \
  --served-model-name policy \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-model-len 12288 \
  --gpu-memory-utilization 0.85 \
  --enforce-eager --dtype bfloat16 \
  --max-num-seqs 8 --max-num-batched-tokens 12288 \
  > "${SRV_LOG}" 2>&1 &
SRV_PID=$!

cleanup() {
  kill "${SRV_PID}" 2>/dev/null || true
  wait "${SRV_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 90); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:24535/v1/models', timeout=2)" >/dev/null 2>&1; then
    echo "vLLM server ready on :24535 (after ${i} checks)"
    break
  fi
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "vLLM server exited prematurely! Tail of log:" >&2
    tail -n 40 "${SRV_LOG}" >&2
    exit 1
  fi
  sleep 2
done

python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:24535/v1/models', timeout=5)" >/dev/null

python -u /workspace/scripts/eval_benchmarks.py \
  --method "${METHOD}" \
  --datasets sciroute_v2,sciroute_dual_visual_v2,sciroute_vision_mandatory_v2,m3sciqa,paperscope_v2 \
  --max-turns 7 --workers 4 \
  --vlm-url http://127.0.0.1:24530/v1 \
  --base-url http://127.0.0.1:24535/v1 \
  --model policy \
  --checkpoint-path "${CKPT_PATH}" \
  --vlm-cache "${VLM_CACHE}" \
  --out-path "${OUT_JSON}"
