#!/usr/bin/env bash
# Canonical VLMEvalKit eval script for Qwen3-VL-8B style checkpoints.
# Mirrors eval_qwen3vl2b_dynamic_temp0_8192.sh — identical eval setting
# (use_vllm, temp=0, max_new_tokens=8192, top_p=0.8, top_k=20,
#  repetition_penalty=1.0, presence_penalty=1.5, dynamic pixels), only the
# base-model cache default differs (Qwen3-VL-8B-Instruct).
#
# For base Qwen3-VL-8B, MODEL_PATH can be omitted (resolved from cache).
#
# Example:
#   GPU_IDS=0 \
#   MODEL_NAME=qwen3vl8b_base_dynamic_temp0_8192 \
#   MODEL_PATH=/path/to/adapter-merged \
#   MODE=all \
#   BACKGROUND=1 \
#   bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_qwen3vl8b_dynamic_temp0_8192.sh

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

if [[ -n "${GPU_IDS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
fi

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-8B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"
# Also accept a local models_local checkout (unsup-opsd/models_local/Qwen3-VL-8B-Instruct)
if [[ -z "${BASE_MODEL_PATH}" && -d "${OPSD_ROOT}/unsup-opsd/models_local/Qwen3-VL-8B-Instruct" ]]; then
  BASE_MODEL_PATH="${OPSD_ROOT}/unsup-opsd/models_local/Qwen3-VL-8B-Instruct"
fi

MODEL_PATH="${MODEL_PATH:-${BASE_MODEL_PATH}}"
MODEL_NAME="${MODEL_NAME:-qwen3vl8b_base_vlmeval_dynamic_temp0_8192}"

DATASETS="${DATASETS:-BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/vlmeval_dynamic_temp0_8192}"
MODE="${MODE:-all}"
REUSE="${REUSE:-1}"
REUSE_AUX="${REUSE_AUX:-all}"
BACKGROUND="${BACKGROUND:-0}"

JUDGE="${JUDGE:-gpt-5.4-mini-2026-03-17}"
JUDGE_PROVIDER="${JUDGE_PROVIDER:-tiktok_azure}"
API_NPROC="${API_NPROC:-8}"
RETRY="${RETRY:-6}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-8}"
JUDGE_RETRY="${JUDGE_RETRY:-6}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi

case "${MODE}" in
  all|infer|eval) ;;
  *)
    echo "MODE must be one of: all, infer, eval. Got: ${MODE}" >&2
    exit 1
    ;;
esac

mkdir -p "${WORK_DIR}/configs" "${WORK_DIR}/batch_logs"
CONFIG_FILE="${WORK_DIR}/configs/${MODEL_NAME}.json"

python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MODEL_PATH}" \
  "${MAX_NEW_TOKENS}" "${TEMPERATURE}" \
  "${TOP_P}" "${TOP_K}" "${REPETITION_PENALTY}" "${PRESENCE_PENALTY}" <<'PY'
import json
import sys

(
    config_file,
    model_name,
    model_path,
    max_new_tokens,
    temperature,
    top_p,
    top_k,
    repetition_penalty,
    presence_penalty,
) = sys.argv[1:10]

config = {
    "model": {
        model_name: {
            "class": "Qwen3VLChat",
            "model_path": model_path,
            "use_custom_prompt": False,
            "use_vllm": True,
            "temperature": float(temperature),
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": float(repetition_penalty),
            "presence_penalty": float(presence_penalty),
            "top_p": float(top_p),
            "top_k": int(top_k),
        }
    }
}

with open(config_file, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
PY

read -r -a DATASET_ARGS <<< "${DATASETS//,/ }"

CMD=(
  /usr/bin/python -u run.py
  --config "${CONFIG_FILE}"
  --data "${DATASET_ARGS[@]}"
  --work-dir "${WORK_DIR}"
  --mode "${MODE}"
  --api-nproc "${API_NPROC}"
  --retry "${RETRY}"
)

if [[ "${REUSE}" == "1" ]]; then
  CMD+=(--reuse)
  CMD+=(--reuse-aux "${REUSE_AUX}")
fi

if [[ "${MODE}" != "infer" ]]; then
  CMD+=(
    --judge "${JUDGE}"
    --judge-args "{\"provider\":\"${JUDGE_PROVIDER}\"}"
    --judge-api-nproc "${JUDGE_API_NPROC}"
    --judge-retry "${JUDGE_RETRY}"
    --judge-timeout "${JUDGE_TIMEOUT}"
  )
fi

echo "Running canonical dynamic temp0 8192 VLMEvalKit eval (Qwen3-VL-8B)"
echo "  model_name:       ${MODEL_NAME}"
echo "  model_path:       ${MODEL_PATH}"
echo "  datasets:         ${DATASETS}"
echo "  work_dir:         ${WORK_DIR}"
echo "  config:           ${CONFIG_FILE}"
echo "  mode:             ${MODE}"
echo "  cuda devices:     ${CUDA_VISIBLE_DEVICES:-all visible}"
echo "  max_new_tokens:   ${MAX_NEW_TOKENS}"
echo "  temperature:      ${TEMPERATURE}"
echo "  reuse_aux:        ${REUSE_AUX}"
echo "  pixels:           min=${MIN_PIXELS:-unset (model default)}, max=${MAX_PIXELS:-unset (model default)}"
echo "  custom_prompt:    false"

if [[ "${BACKGROUND}" == "1" ]]; then
  TS="$(date -u +%Y%m%d%H%M%S)"
  LOG_FILE="${WORK_DIR}/batch_logs/${MODEL_NAME}.${DATASETS//,/_}.${MODE}_${TS}.log"
  setsid "${CMD[@]}" > "${LOG_FILE}" 2>&1 < /dev/null &
  echo "pid=$!"
  echo "log=${LOG_FILE}"
else
  "${CMD[@]}"
fi
