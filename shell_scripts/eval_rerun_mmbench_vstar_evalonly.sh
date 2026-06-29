#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <config_json> <work_dir> <log_file>" >&2
  exit 2
fi

CONFIG_JSON="$1"
WORK_DIR="$2"
LOG_FILE="$3"

REPO_DIR="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit"
KEY_CONF="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/config/key.conf"
JUDGE_ARGS_JSON='{"provider":"tiktok_azure"}'

cd "$REPO_DIR"
set -a
source "$KEY_CONF"
set +a

python run.py \
  --config "$CONFIG_JSON" \
  --data MMBench_DEV_EN VStarBench \
  --work-dir "$WORK_DIR" \
  --mode eval \
  --reuse \
  --judge gpt-5.4-mini-2026-03-17 \
  --judge-args "$JUDGE_ARGS_JSON" \
  --judge-api-nproc 32 \
  --judge-retry 6 \
  --judge-timeout 600 \
  > "$LOG_FILE" 2>&1
