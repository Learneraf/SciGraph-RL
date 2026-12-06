#!/usr/bin/env bash
set -euo pipefail
export PATH=/opt/conda/bin:$PATH
unset MACA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/src
cd /workspace
python /workspace/results/v2/verify_step2a.py
