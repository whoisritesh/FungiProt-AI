#!/usr/bin/env bash
set -euo pipefail
cd /data/kanaka/ritesh/FungiProt-AI
SCRIPT_PATH="${1:?Usage: bash jobs/launch_gpu_job.sh scripts/your_script.py}"
LOG_NAME="logs/$(basename "$SCRIPT_PATH" .py)_$(date +%Y%m%d_%H%M%S).log"

export TORCH_HOME=/data/kanaka/ritesh/.cache/torch
export CUDA_VISIBLE_DEVICES=0

nohup nice -n 10 python -u "$SCRIPT_PATH" > "$LOG_NAME" 2>&1 &
echo "Launched PID $! -> logging to $LOG_NAME"
