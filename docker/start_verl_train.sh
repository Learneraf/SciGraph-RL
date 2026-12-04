#!/usr/bin/env bash
set -euo pipefail

# Dedicated veRL GRPO training container on idle MetaX GPUs 2,3,5,6 (leaving GPU 0 VLM and GPU 4 router-experiments untouched).
IMAGE="cr.metax-tech.com/public-ai-release/maca/verl:0.8.0-maca.ai3.7.1.9-torch2.8-py312-ubuntu22.04-amd64"
CONTAINER_NAME="${CONTAINER_NAME:-scigraph-rl-train}"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-2,3,5,6}"

mkdir -p /home/metax/agent/.cache/huggingface
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "Starting ${CONTAINER_NAME} on MetaX GPUs ${GPU_IDS}..."
docker run -d \
  --name "${CONTAINER_NAME}" \
  --device=/dev/dri \
  --device=/dev/mxcd \
  --security-opt label=disable \
  --ipc=host \
  --network=host \
  --shm-size=32g \
  -e CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_HUB_DISABLE_XET=1 \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTHONPATH=/workspace/src \
  -v /home/metax/agent:/workspace \
  -v /home/metax/temp_test/vllm-cache/modelscope:/shared_models:ro \
  -w /workspace \
  "${IMAGE}" \
  /bin/bash -c "sleep infinity"
