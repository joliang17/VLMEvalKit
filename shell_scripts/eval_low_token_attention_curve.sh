#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"

MODEL_PATH="${MODEL_PATH:-}"
MODEL_NAME="${MODEL_NAME:-}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/low_token_attention_eval_20260624}"
DATASETS="${DATASETS:-VStarBench,MMStar,MMBench_DEV_EN}"
TOKEN_BUDGETS="${TOKEN_BUDGETS:-128,256,512,768,1536,dynamic}"
MODE="${MODE:-all}"
USE_CUSTOM_PROMPT="${USE_CUSTOM_PROMPT:-true}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
EXTRA_MODEL_KWARGS_JSON="${EXTRA_MODEL_KWARGS_JSON:-{}}"
USE_VLLM="${USE_VLLM:-true}"
REUSE="${REUSE:-true}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
JUDGE_ARGS_JSON="${JUDGE_ARGS_JSON:-{\"provider\":\"tiktok_azure\"}}"
API_NPROC="${API_NPROC:-32}"
RETRY="${RETRY:-6}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-32}"
JUDGE_RETRY="${JUDGE_RETRY:-6}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"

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
  MODEL_NAME="$(basename "${MODEL_PATH}")"
fi

if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${WORK_DIR}/configs" "${WORK_DIR}/logs"

echo "Low-token attention curve eval"
echo "  model name:    ${MODEL_NAME}"
echo "  model path:    ${MODEL_PATH}"
echo "  datasets:      ${DATASETS}"
echo "  token budgets: ${TOKEN_BUDGETS}"
echo "  work dir:      ${WORK_DIR}"
echo "  custom prompt: ${USE_CUSTOM_PROMPT}"
echo "  thinking:      ${ENABLE_THINKING}"
echo "  max_new:       ${MAX_NEW_TOKENS}"
echo "  temp/top:      ${TEMPERATURE} / ${TOP_P} / ${TOP_K}"

IFS=',' read -r -a TOKEN_ARRAY <<< "${TOKEN_BUDGETS}"

for TOKEN_BUDGET in "${TOKEN_ARRAY[@]}"; do
  TOKEN_BUDGET="$(echo "${TOKEN_BUDGET}" | xargs)"
  [[ -z "${TOKEN_BUDGET}" ]] && continue

  CONDITION="fixed_${TOKEN_BUDGET}"
  PIXELS=""
  if [[ "${TOKEN_BUDGET}" == "dynamic" || "${TOKEN_BUDGET}" == "default" ]]; then
    CONDITION="dynamic_default"
  else
    PIXELS=$((TOKEN_BUDGET * 28 * 28))
  fi

  RUN_MODEL_NAME="${MODEL_NAME}_${CONDITION}"
  CONFIG_FILE="${WORK_DIR}/configs/${RUN_MODEL_NAME}.json"
  LOG_FILE="${WORK_DIR}/logs/${RUN_MODEL_NAME}.log"

  python - "${CONFIG_FILE}" "${RUN_MODEL_NAME}" "${MODEL_PATH}" "${DATASETS}" "${PIXELS}" \
    "${USE_CUSTOM_PROMPT}" "${ENABLE_THINKING}" "${MAX_NEW_TOKENS}" "${TEMPERATURE}" \
    "${TOP_P}" "${TOP_K}" "${REPETITION_PENALTY}" "${PRESENCE_PENALTY}" \
    "${USE_VLLM}" "${EXTRA_MODEL_KWARGS_JSON}" <<'PY'
import json
import sys

(
    config_file,
    model_name,
    model_path,
    datasets_csv,
    pixels,
    use_custom_prompt,
    enable_thinking,
    max_new_tokens,
    temperature,
    top_p,
    top_k,
    repetition_penalty,
    presence_penalty,
    use_vllm,
    extra_model_kwargs_json,
) = sys.argv[1:16]

datasets = [x.strip() for x in datasets_csv.split(",") if x.strip()]
model_cfg = {
    "class": "Qwen3VLChat",
    "model_path": model_path,
    "use_custom_prompt": use_custom_prompt.lower() == "true",
    "enable_thinking": enable_thinking.lower() == "true",
    "max_new_tokens": int(max_new_tokens),
    "temperature": float(temperature),
    "top_p": float(top_p),
    "top_k": int(top_k),
    "repetition_penalty": float(repetition_penalty),
    "presence_penalty": float(presence_penalty),
    "use_vllm": use_vllm.lower() == "true",
}
if pixels:
    model_cfg["min_pixels"] = int(pixels)
    model_cfg["max_pixels"] = int(pixels)
extra = json.loads(extra_model_kwargs_json)
model_cfg.update(extra)

config = {
    "model": {model_name: model_cfg},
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

  echo "[$(date -Iseconds)] Running ${RUN_MODEL_NAME}" | tee "${LOG_FILE}"
  echo "  config: ${CONFIG_FILE}" | tee -a "${LOG_FILE}"
  echo "  pixels: ${PIXELS:-dynamic-default}" | tee -a "${LOG_FILE}"

  CMD=(
    python run.py
    --config "${CONFIG_FILE}"
    --data ${DATASETS//,/ }
    --work-dir "${WORK_DIR}"
    --mode "${MODE}"
    --api-nproc "${API_NPROC}"
    --retry "${RETRY}"
    --judge "${JUDGE_MODEL}"
    --judge-args "${JUDGE_ARGS_JSON}"
    --judge-api-nproc "${JUDGE_API_NPROC}"
    --judge-retry "${JUDGE_RETRY}"
    --judge-timeout "${JUDGE_TIMEOUT}"
  )
  if [[ "${USE_VLLM}" == "true" ]]; then
    CMD+=(--use-vllm)
  fi
  if [[ "${REUSE}" == "true" ]]; then
    CMD+=(--reuse)
  fi

  "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
done

python "${REPO_ROOT}/tools/organize_curated_by_model.py" || true
python "${REPO_ROOT}/tools/render_experiment_report.py" || true
