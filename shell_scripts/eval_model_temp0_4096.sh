#!/usr/bin/env bash
# Generic Qwen3-VL-2B temp0/4096 eval entrypoint.
#
# Examples:
#   # Merged model or base model path:
#   GPU_IDS=0 MODEL_PATH=/path/to/merged MODEL_NAME=my_model \
#     DATASETS=BLINK,MMStar bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_model_temp0_4096.sh
#
#   # LoRA checkpoint; automatically merges to checkpoint-N-merged if needed:
#   GPU_IDS=1 CKPT_PATH=/path/to/checkpoint-100 MODEL_NAME=my_ckpt100 \
#     DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI \
#     BACKGROUND=1 bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_model_temp0_4096.sh
#
#   # High-SM-utilization mode: serve with vLLM's OpenAI endpoint and drive
#   # inference through concurrent API requests instead of the serial
#   # offline loop (~5x throughput on prefill-heavy benchmarks; needs a
#   # merged model path, LoRA checkpoints are not auto-merged in this mode).
#   # Expect small (~1-2pt) accuracy deltas vs offline: PNG-lossless image
#   # encoding closes most of the gap, but batched vs single-sequence
#   # decoding on GPU is not bit-exact even at temperature=0.
#   BACKEND=vllm_server GPU_IDS=0 MODEL_PATH=/path/to/merged MODEL_NAME=my_model \
#     DATASETS=BLINK,MMStar bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_model_temp0_4096.sh
#
# Positional shorthand:
#   bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_model_temp0_4096.sh /path/to/model_or_ckpt "BLINK,MMStar" 0 my_run

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

INPUT_PATH="${1:-}"
DATASETS_ARG="${2:-}"
GPU_ARG="${3:-}"
MODEL_NAME_ARG="${4:-}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
# VLMEvalKit's default dataset cache (~/LMUData) lives on the container's local
# overlay filesystem, not the shared NAS -- it silently empties on pod
# reschedule/restart, forcing a re-download (and re-hitting the proxy TLS cert
# issue, see docs/queued_experiments_20260713.md) every time. Point it at the
# shared, persistent project cache instead.
export LMUData="${LMUData:-${CACHE_ROOT}/LMUData}"
mkdir -p "${LMUData}"
# 同理 HF_HOME：MME-RealWorld 这类数据集的 tsv 是生成在 HF 缓存的 snapshot 目录里的
# (vlmeval/dataset/image_mcq.py: get_cache_path(repo_id) -> generate_tsv(dataset_path))。
# 不指向 NAS 缓存的话，容器里 get_cache_path 返回 None -> snapshot_download -> 无外网 ->
# "combination failed ... skipping"（2026-08-06 8 个 MME job 全灭即此因）。
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
# 且必须 offline：MME-RealWorld 的 tsv 是 generate_tsv() 在本机现拼的，与作者用不同 pandas
# 生成的版本 md5 天然对不上，check_integrity 必失败 → 走 snapshot_download → 容器无网即挂。
# HF_HUB_OFFLINE=1 让 snapshot_download 直接返回本地 snapshot 路径，不联网（实测：代理指向
# 黑洞时 MME-RealWorld-CN 仍能加载 5917 行）。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

export EVAL_SETTING_VERSION="${EVAL_SETTING_VERSION:-qwen3vl2b_temp0_4096_generic}"
export DATASETS="${DATASETS_ARG:-${DATASETS:-BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI}}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
export TEMPERATURE="${TEMPERATURE:-0.0}"
export TOP_P="${TOP_P:-0.8}"
export TOP_K="${TOP_K:-20}"
export REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
export PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
export JUDGE="${JUDGE:-gpt-5.4-mini-2026-03-17}"
export JUDGE_PROVIDER="${JUDGE_PROVIDER:-tiktok_azure}"
export JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
export JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-}"
export KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export REUSE="${REUSE:-1}"
export REUSE_AUX="${REUSE_AUX:-all}"
BACKEND="${BACKEND:-offline}"

if [[ -n "${GPU_ARG}" ]]; then
  export GPU_IDS="${GPU_ARG}"
fi

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-2B-Instruct"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"

if [[ -n "${INPUT_PATH}" && -z "${MODEL_PATH:-}" && -z "${CKPT_PATH:-}" ]]; then
  if [[ -f "${INPUT_PATH}/config.json" ]]; then
    export MODEL_PATH="${INPUT_PATH}"
  elif [[ -f "${INPUT_PATH}/adapter_config.json" ]]; then
    export CKPT_PATH="${INPUT_PATH}"
  else
    echo "Input path is neither a merged/base model nor a LoRA checkpoint: ${INPUT_PATH}" >&2
    echo "Expected config.json or adapter_config.json under the path." >&2
    exit 1
  fi
fi

if [[ -z "${MODEL_PATH:-}" && -z "${CKPT_PATH:-}" ]]; then
  export MODEL_PATH="${BASE_MODEL_PATH}"
fi

if [[ -n "${MODEL_NAME_ARG}" ]]; then
  export MODEL_NAME="${MODEL_NAME_ARG}"
elif [[ -z "${MODEL_NAME:-}" ]]; then
  source_path="${MODEL_PATH:-${CKPT_PATH:-${BASE_MODEL_PATH}}}"
  base_name="$(basename "${source_path%/}")"
  export MODEL_NAME="${base_name}_temp0_4096"
fi

export WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/${MODEL_NAME}_${EVAL_SETTING_VERSION}_eval}"

echo "Running generic temp0/4096 eval"
echo "  model_name:       ${MODEL_NAME}"
echo "  model_path:       ${MODEL_PATH:-<unset>}"
echo "  ckpt_path:        ${CKPT_PATH:-<unset>}"
echo "  base_model_path:  ${BASE_MODEL_PATH:-<unset>}"
echo "  datasets:         ${DATASETS}"
echo "  gpu_ids:          ${GPU_IDS:-all visible}"
echo "  work_dir:         ${WORK_DIR}"
echo "  max_new_tokens:   ${MAX_NEW_TOKENS}"
echo "  temperature:      ${TEMPERATURE}"
echo "  backend:          ${BACKEND}"

if [[ "${BACKEND}" == "vllm_server" ]]; then
  if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "BACKEND=vllm_server requires a merged MODEL_PATH (LoRA CKPT_PATH auto-merge is offline-only)." >&2
    exit 1
  fi
  exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eval_via_vllm_server.sh"
elif [[ "${BACKEND}" != "offline" ]]; then
  echo "Unknown BACKEND: ${BACKEND} (expected 'offline' or 'vllm_server')" >&2
  exit 1
fi

exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_merge_infer_normal_score.sh
