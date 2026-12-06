#!/usr/bin/env bash
set -euo pipefail
export PATH=/opt/conda/bin:$PATH
unset MACA_VISIBLE_DEVICES
cd /workspace
export CUDA_VISIBLE_DEVICES=2 N_GPUS=1 TP_SIZE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/src
export XDG_CACHE_HOME=/workspace/results/v2/runtime_cache
export VLLM_CACHE_ROOT=/workspace/results/v2/runtime_cache/vllm
export TRITON_CACHE_DIR=/workspace/results/v2/runtime_cache/triton
export TORCHINDUCTOR_CACHE_DIR=/workspace/results/v2/runtime_cache/torchinductor
export REWARD_MODE=ours
export MODEL_PATH=/workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged
export EXPERIMENT_NAME=grpo_ours_exploratory_s101
export SEED=101 VAL_BEFORE_TRAIN=True TEST_FREQ=12
export LORA_RANK=24 LORA_ALPHA=48 ROLLOUT_N=4 TRAIN_BATCH_SIZE=8
export LR=1.5e-5 KL_COEF=0.01
export MAX_PROMPT_LEN=1536 MAX_RESPONSE_LEN=4096 MAX_MODEL_LEN=6144 MAX_TURNS=7
export TOTAL_STEPS=36 SAVE_FREQ=36
export ROLLOUT_DATA_DIR=/workspace/results/v2/rollouts_grpo_ours_exploratory_s101
test ! -e /workspace/checkpoints/verl/grpo_ours_exploratory_s101
test ! -e /workspace/results/v2/logs/ours_exploratory_s101.log
env | sort > /workspace/results/v2/step2b1_train_env.txt
set +e
bash scripts/run_grpo_train.sh \
  trainer.validation_data_dir=/workspace/results/v2/validation_grpo_ours_exploratory_s101 \
  > /workspace/results/v2/logs/ours_exploratory_s101.log 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > /workspace/results/v2/step2b1_train_exitcode.txt
exit "$rc"
