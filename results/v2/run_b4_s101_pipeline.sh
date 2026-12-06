#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/conda/bin:${PATH}"
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"
unset MACA_VISIBLE_DEVICES

mkdir -p /workspace/results/v2/logs

echo "=== [1/3] Training b4_matched_exploratory_s101 (SEED=101, VAL_BEFORE_TRAIN=True, TEST_FREQ=12) ==="
CUDA_VISIBLE_DEVICES=2 \
N_GPUS=1 \
TP_SIZE=1 \
REWARD_MODE=b4_matched \
MODEL_PATH=/workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged \
EXPERIMENT_NAME=grpo_b4_matched_exploratory_s101 \
DEFAULT_LOCAL_DIR=/workspace/checkpoints/verl/grpo_b4_matched_exploratory_s101 \
ROLLOUT_DATA_DIR=/workspace/results/v2/rollouts_grpo_b4_matched_exploratory_s101 \
SEED=101 \
VAL_BEFORE_TRAIN=True \
TEST_FREQ=12 \
LORA_RANK=24 \
LORA_ALPHA=48 \
ROLLOUT_N=4 \
TRAIN_BATCH_SIZE=8 \
LR=1.5e-5 \
KL_COEF=0.01 \
MAX_PROMPT_LEN=1536 \
MAX_RESPONSE_LEN=4096 \
MAX_MODEL_LEN=6144 \
MAX_TURNS=7 \
TOTAL_STEPS=36 \
SAVE_FREQ=36 \
bash /workspace/scripts/run_grpo_train.sh \
  trainer.validation_data_dir=/workspace/results/v2/validation_grpo_b4_matched_exploratory_s101 \
  > /workspace/results/v2/logs/b4_matched_exploratory_s101.log 2>&1

echo "=== [2/3] Merging b4_matched_exploratory_s101 global_step_36 ==="
python /workspace/scripts/merge_verl_ckpt.py \
  --actor-dir /workspace/checkpoints/verl/grpo_b4_matched_exploratory_s101/global_step_36/actor \
  --base-dir /workspace/checkpoints/qwen2.5-7b-sft-exp-p3-merged \
  --target-dir /workspace/checkpoints/qwen2.5-7b-grpo-b4-matched-exploratory-s101-merged

echo "=== [3/3] Evaluating b4_matched_exploratory_s101 on all 5 v2 benchmarks ==="
bash /workspace/results/v2/eval_one_ckpt_v2.sh \
  /workspace/checkpoints/qwen2.5-7b-grpo-b4-matched-exploratory-s101-merged \
  b4_matched \
  /workspace/results/v2/eval_b4_matched_exploratory_s101_v2.json \
  /workspace/results/v2/vlm_cache_b4_matched_exploratory_s101.jsonl \
  /workspace/results/v2/server_b4_matched_exploratory_s101.log

echo "=== ALL DONE: b4_matched_exploratory_s101 ==="
