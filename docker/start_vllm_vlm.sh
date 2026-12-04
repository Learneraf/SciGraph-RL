#!/usr/bin/env bash
set -euo pipefail

# Dedicated VLM inference server on MetaX GPU 0 (leaving GPU 4 router-experiments untouched).
IMAGE="cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py312-ubuntu22.04-amd64"
CONTAINER_NAME="${CONTAINER_NAME:-scigraph-vlm-metax}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
PORT="${PORT:-24530}"
GPU_ID="${MACA_VISIBLE_DEVICES:-0}"

mkdir -p /home/metax/agent/.cache
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "Starting ${CONTAINER_NAME} on MetaX GPU ${GPU_ID}, port ${PORT}..."
docker run -d \
  --name "${CONTAINER_NAME}" \
  --device=/dev/dri \
  --device=/dev/mxcd \
  --security-opt label=disable \
  --ipc=host \
  --network=host \
  -e MACA_VISIBLE_DEVICES="${GPU_ID}" \
  -e HF_HUB_DISABLE_XET=1 \
  -e TOKENIZERS_PARALLELISM=false \
  -e MODEL_ID="${MODEL_ID}" \
  -e PORT="${PORT}" \
  -v /home/metax/agent:/workspace \
  -v /home/metax/agent/.cache:/root/.cache \
  -w /workspace \
  "${IMAGE}" \
  /bin/bash -lc '
    set -euo pipefail
    if [[ -f /etc/profile.d/conda.sh ]]; then source /etc/profile.d/conda.sh; fi
    MODEL_SOURCE="${MODEL_ID}"
    MS_LOCAL_DIR="/root/.cache/modelscope/qwen2.5-vl-7b-instruct"
    if [[ -d "${MS_LOCAL_DIR}" ]] && [[ -f "${MS_LOCAL_DIR}/config.json" ]]; then
      MODEL_SOURCE="${MS_LOCAL_DIR}"
      echo "Using cached local ModelScope weights: ${MODEL_SOURCE}"
    else
      if curl -sI --connect-timeout 4 "https://huggingface.co" >/dev/null 2>&1; then
        echo "HuggingFace reachable; loading ${MODEL_ID} from HuggingFace..."
      else
        echo "HuggingFace unreachable; downloading ${MODEL_ID} via ModelScope into ${MS_LOCAL_DIR}..."
        if ! python -c "import modelscope" >/dev/null 2>&1; then
          python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple modelscope
        fi
        python -c "import sys; from modelscope import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])" "${MODEL_ID}" "${MS_LOCAL_DIR}"
        MODEL_SOURCE="${MS_LOCAL_DIR}"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      fi
    fi
    exec vllm serve "${MODEL_SOURCE}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --served-model-name Qwen2.5-VL-7B-Instruct \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --enforce-eager \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.80
  '
