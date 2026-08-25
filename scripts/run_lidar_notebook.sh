#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/payload_rl/notebook_logs
LOG="results/payload_rl/notebook_logs/lidar_$(date +%Y%m%d_%H%M%S).log"
source /home/cv_test/torch_env/bin/activate
export JUPYTER_CONFIG_DIR=/tmp/payload_rl_jupyter/config
export JUPYTER_DATA_DIR=/tmp/payload_rl_jupyter/data
export JUPYTER_RUNTIME_DIR=/tmp/payload_rl_jupyter/runtime
mkdir -p "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" "$JUPYTER_RUNTIME_DIR"
exec jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=600 \
  notebooks/lidar_matched_validation.ipynb >"$LOG" 2>&1
