#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"

MODEL_PATH="${MODEL_PATH:-}"
MODEL_NAME="${MODEL_NAME:-}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl2b_full256_eval}"
DATASETS="${DATASETS:-MMStar,MMBench_DEV_EN,VStarBench}"
MODE="${MODE:-all}"
VISUAL_TOKENS="${VISUAL_TOKENS:-256}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
USE_CUSTOM_PROMPT="${USE_CUSTOM_PROMPT:-true}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-2B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"

if [[ -z "${MODEL_PATH}" ]]; then
  MODEL_PATH="${BASE_MODEL_PATH}"
fi

if [[ -z "${MODEL_NAME}" ]]; then
  MODEL_NAME="$(basename "${MODEL_PATH}")_full${VISUAL_TOKENS}"
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi

PIXELS=$((VISUAL_TOKENS * 28 * 28))

if [[ -z "${MASTER_PORT:-}" ]]; then
  export MASTER_PORT="$(
    python - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(('', 0))
    print(sock.getsockname()[1])
PY
  )"
fi

mkdir -p "${WORK_DIR}"
CONFIG_FILE="${WORK_DIR}/${MODEL_NAME}_config.json"
python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MODEL_PATH}" "${DATASETS}" "${PIXELS}" "${USE_CUSTOM_PROMPT}" "${ENABLE_THINKING}" "${MAX_NEW_TOKENS}" "${TEMPERATURE}" "${TOP_P}" "${TOP_K}" "${REPETITION_PENALTY}" "${PRESENCE_PENALTY}" <<'PY'
import json
import sys

config_file, model_name, model_path, datasets_csv, pixels, use_custom_prompt, enable_thinking, max_new_tokens, temperature, top_p, top_k, repetition_penalty, presence_penalty = sys.argv[1:14]
datasets = [x.strip() for x in datasets_csv.split(",") if x.strip()]
pixels = int(pixels)
use_custom_prompt = use_custom_prompt.lower() == "true"
enable_thinking = enable_thinking.lower() == "true"
max_new_tokens = int(max_new_tokens)
temperature = float(temperature)
top_p = float(top_p)
top_k = int(top_k)
repetition_penalty = float(repetition_penalty)
presence_penalty = float(presence_penalty)
config = {
    "model": {
        model_name: {
            "class": "Qwen3VLChat",
            "model_path": model_path,
            "min_pixels": pixels,
            "max_pixels": pixels,
            "enable_thinking": enable_thinking,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "use_custom_prompt": use_custom_prompt,
        }
    },
    "data": {
        dataset: {
            "class": "ImageMCQDataset",
            "dataset": dataset,
        }
        for dataset in datasets
    },
}
with open(config_file, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
PY

echo "Running VLMEvalKit full_${VISUAL_TOKENS}"
echo "  model name: ${MODEL_NAME}"
echo "  model path: ${MODEL_PATH}"
echo "  datasets:   ${DATASETS}"
echo "  pixels:     ${PIXELS}"
echo "  work dir:   ${WORK_DIR}"
echo "  config:     ${CONFIG_FILE}"
echo "  nproc:      ${NPROC_PER_NODE}"
echo "  custom:     ${USE_CUSTOM_PROMPT}"
echo "  thinking:   ${ENABLE_THINKING}"
echo "  max_new:    ${MAX_NEW_TOKENS}"
echo "  temp/top:   ${TEMPERATURE} / ${TOP_P} / ${TOP_K}"

if [[ "${NPROC_PER_NODE}" == "1" ]]; then
  python run.py \
    --config "${CONFIG_FILE}" \
    --data ${DATASETS//,/ } \
    --work-dir "${WORK_DIR}" \
    --mode "${MODE}" \
    --use-vllm \
    --reuse \
    "$@"
else
  torchrun --nproc-per-node="${NPROC_PER_NODE}" --master-port="${MASTER_PORT}" run.py \
    --config "${CONFIG_FILE}" \
    --work-dir "${WORK_DIR}" \
    --mode "${MODE}" \
    --use-vllm \
    --reuse \
    "$@"
fi

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
