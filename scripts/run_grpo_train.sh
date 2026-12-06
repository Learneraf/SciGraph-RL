#!/usr/bin/env bash
set -euo pipefail

# Parameterized veRL 0.8.0 multi-turn GRPO launcher for SciGraph-RL (run inside scigraph-rl-train).
REWARD_MODE="${REWARD_MODE:-ours}"
if [[ -n "${REWARD_CONFIG_OVERRIDE:-}" ]]; then
  REWARD_CONFIG="${REWARD_CONFIG_OVERRIDE}"
elif [[ "${REWARD_MODE}" == "b4_matched" ]]; then
  REWARD_CONFIG="/workspace/configs/reward_b4_matched.yaml"
elif [[ "${REWARD_MODE}" == "b4_uniform" ]]; then
  REWARD_CONFIG="/workspace/configs/reward_b4_uniform.yaml"
else
  REWARD_CONFIG="/workspace/configs/reward_ours.yaml"
fi

MODEL_PATH="${MODEL_PATH:-/shared_models/qwen2.5-coder-1.5b-instruct}"
if [[ -d "${MODEL_PATH}" ]] && [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  FIRST_SNAP="$(find "${MODEL_PATH}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  if [[ -n "${FIRST_SNAP}" ]]; then
    MODEL_PATH="${FIRST_SNAP}"
  fi
fi

SMOKE="${SMOKE:-0}"
if [[ "${SMOKE}" == "1" ]]; then
  TRAIN_FILES="${TRAIN_FILES:-/workspace/data/processed/smoke_train.parquet}"
  VAL_FILES="${VAL_FILES:-/workspace/data/processed/smoke_val.parquet}"
  TOOL_CONFIG="${TOOL_CONFIG:-/workspace/configs/verl_grpo_tools_smoke.yaml}"
else
  TRAIN_FILES="${TRAIN_FILES:-/workspace/data/processed/sciroute_train.parquet}"
  VAL_FILES="${VAL_FILES:-/workspace/data/processed/sciroute_val.parquet}"
  if [[ "${REWARD_MODE}" == "b4_matched" ]]; then
    TOOL_CONFIG="${TOOL_CONFIG:-/workspace/configs/verl_grpo_tools_sciroute_train_b4_matched.yaml}"
  else
    TOOL_CONFIG="${TOOL_CONFIG:-/workspace/configs/verl_grpo_tools_sciroute_train.yaml}"
  fi
  for required_file in "${TRAIN_FILES}" "${VAL_FILES}" "${TOOL_CONFIG}" "${REWARD_CONFIG}"; do
    if [[ ! -f "${required_file}" ]]; then
      echo "Missing required training file: ${required_file}" >&2
      exit 1
    fi
  done
  # Check graph/env paths as well, before touching Ray or loading model weights.
  python3 - "${TOOL_CONFIG}" <<'PYCHECK'
import sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
for tool in cfg["tools"]:
    for key in ("graph_path", "env_config_path"):
        path = Path(tool["config"][key])
        if not path.is_file():
            raise SystemExit(f"Missing required training file: {path}")
    if Path(tool["config"]["graph_path"]).name != "sciroute_train_graph.json":
        raise SystemExit("Training requires the induced sciroute_train_graph.json; use SMOKE=1 only for explicit smoke runs")
PYCHECK
fi
N_GPUS="${N_GPUS:-2}"
# Keep TP_SIZE aligned with N_GPUS on MetaX verl:0.8.0 so vLLMHttpServer matches visible GPUs cleanly.
TP_SIZE="${TP_SIZE:-${N_GPUS}}"
TOTAL_STEPS="${TOTAL_STEPS:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
ROLLOUT_N="${ROLLOUT_N:-2}"
MAX_TURNS="${MAX_TURNS:-7}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-3072}"
KL_COEF="${KL_COEF:-0.0005}"

LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LR="${LR:-1e-6}"
MODEL_DTYPE="${MODEL_DTYPE:-bf16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.45}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-6144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
OPT_OFFLOAD="${OPT_OFFLOAD:-False}"
GRAD_CKPT="${GRAD_CKPT:-True}"
SAVE_FREQ="${SAVE_FREQ:--1}"
# Verified against installed veRL 0.8.0.dev configs (CPU-only inspection).
SEED="${SEED:-42}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
TEST_FREQ="${TEST_FREQ:-12}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-grpo_${REWARD_MODE}}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-/workspace/checkpoints/verl/${EXPERIMENT_NAME}}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-/workspace/results/rollouts_${EXPERIMENT_NAME}}"

EXTRA_ARGS=()
if [[ "${LORA_RANK}" -gt 0 ]]; then
  EXTRA_ARGS+=(
    "actor_rollout_ref.model.lora_rank=${LORA_RANK}"
    "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
    "actor_rollout_ref.model.target_modules=all-linear"
    "actor_rollout_ref.rollout.load_format=safetensors"
    "actor_rollout_ref.rollout.layered_summon=True"
  )
fi

unset MACA_VISIBLE_DEVICES
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export SCIGRAPH_REWARD_CONFIG="${REWARD_CONFIG}"
export SCIGRAPH_TRACE_HMAC_KEY="${SCIGRAPH_TRACE_HMAC_KEY:-$(python3 -c 'import secrets; print(secrets.token_hex(32))')}"

ray stop --force >/dev/null 2>&1 || true

exec /opt/conda/bin/python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.seed="${SEED}" \
  actor_rollout_ref.actor.data_loader_seed="${SEED}" \
  data.train_files="${TRAIN_FILES}" \
  data.val_files="${VAL_FILES}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_batch_size="${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESPONSE_LEN}" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing="${GRAD_CKPT}" \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
  actor_rollout_ref.actor.fsdp_config.model_dtype="${MODEL_DTYPE}" \
  actor_rollout_ref.actor.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPT_OFFLOAD}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_TURNS}" \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=4096 \
  actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=right \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.model_dtype="${MODEL_DTYPE}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  reward.custom_reward_function.path=/workspace/src/scigraph_rl/rl/verl_reward_bridge.py \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger=console \
  trainer.project_name=scigraph_rl \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.default_local_dir="${DEFAULT_LOCAL_DIR}" \
  trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
