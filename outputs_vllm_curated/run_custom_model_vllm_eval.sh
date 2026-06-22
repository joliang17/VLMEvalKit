#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

usage() {
  cat >&2 <<'EOF'
Usage:
  DATASETS=BLINK,MMStar [GPU_IDS=0] outputs_vllm_curated/run_custom_model_vllm_eval.sh /abs/path/to/checkpoint-or-merged

Required:
  DATASETS      Comma or space separated VLMEvalKit dataset names.
  model path    First positional argument. May point to either:
                - a merged model directory containing config.json
                - a LoRA checkpoint directory containing adapter_config.json

Optional:
  GPU_IDS       GPU pool for inference. Default: 0
  MODEL_NAME    Report/output model name. Default: basename of model path.
  WORK_DIR      Temporary VLMEvalKit work dir. Default: outputs_vllm_curated/custom_${MODEL_NAME}
  BASE_MODEL_PATH      Base model for auto-merge. Default: latest local Qwen3-VL-4B snapshot.
  MERGED_MODEL_PATH    Auto-merge output path. Default: ${MODEL_PATH}-merged
  MERGE_DTYPE          Auto-merge dtype. Default: bfloat16
  MERGE_DEVICE_MAP     Auto-merge device map. Default: auto
  DRY_RUN=1     Print inference/eval commands without launching them.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$#" -ne 1 ]]; then
  usage
  exit 2
fi

MODEL_PATH="$1"
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path is not a directory: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ -z "${DATASETS:-}" ]]; then
  echo "DATASETS is required. Example: DATASETS=BLINK,MMStar" >&2
  usage
  exit 2
fi

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-$(cd "${OPSD_ROOT}/.." && pwd)/cache}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
MERGE_SCRIPT="${MERGE_SCRIPT:-${UNSUP_ROOT}/eval/merge.py}"
BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-4B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"
MERGE_DTYPE="${MERGE_DTYPE:-bfloat16}"
MERGE_DEVICE_MAP="${MERGE_DEVICE_MAP:-auto}"

if [[ -f "${MODEL_PATH}/config.json" ]]; then
  RESOLVED_MODEL_PATH="${MODEL_PATH}"
  echo "[merge] using provided merged model: ${RESOLVED_MODEL_PATH}"
else
  if [[ ! -f "${MODEL_PATH}/adapter_config.json" ]]; then
    echo "Model path is neither a merged model nor a LoRA checkpoint: ${MODEL_PATH}" >&2
    echo "Expected ${MODEL_PATH}/config.json or ${MODEL_PATH}/adapter_config.json" >&2
    exit 1
  fi
  if [[ ! -f "${MERGE_SCRIPT}" ]]; then
    echo "Merge script not found: ${MERGE_SCRIPT}" >&2
    exit 1
  fi
  if [[ -z "${BASE_MODEL_PATH}" || ! -f "${BASE_MODEL_PATH}/config.json" ]]; then
    echo "Unable to find local Qwen3-VL-4B-Instruct base snapshot under ${BASE_REPO_CACHE}/snapshots" >&2
    echo "Set BASE_MODEL_PATH to a valid base model path." >&2
    exit 1
  fi
  RESOLVED_MODEL_PATH="${MERGED_MODEL_PATH:-${MODEL_PATH}-merged}"
  if [[ -f "${RESOLVED_MODEL_PATH}/config.json" ]]; then
    echo "[merge] using existing merged model: ${RESOLVED_MODEL_PATH}"
  else
    echo "[merge] merging LoRA checkpoint"
    echo "  lora:       ${MODEL_PATH}"
    echo "  base:       ${BASE_MODEL_PATH}"
    echo "  output:     ${RESOLVED_MODEL_PATH}"
    echo "  dtype:      ${MERGE_DTYPE}"
    echo "  device_map: ${MERGE_DEVICE_MAP}"
    echo "  cmd: python ${MERGE_SCRIPT} --lora_path ${MODEL_PATH} --base_model ${BASE_MODEL_PATH} --output_path ${RESOLVED_MODEL_PATH} --dtype ${MERGE_DTYPE} --device_map ${MERGE_DEVICE_MAP}"
    if [[ "${DRY_RUN:-0}" != "1" ]]; then
      python "${MERGE_SCRIPT}" \
        --lora_path "${MODEL_PATH}" \
        --base_model "${BASE_MODEL_PATH}" \
        --output_path "${RESOLVED_MODEL_PATH}" \
        --dtype "${MERGE_DTYPE}" \
        --device_map "${MERGE_DEVICE_MAP}"
    fi
  fi
  if [[ "${DRY_RUN:-0}" != "1" && ! -f "${RESOLVED_MODEL_PATH}/config.json" ]]; then
    echo "Merged model is missing config.json after merge: ${RESOLVED_MODEL_PATH}" >&2
    exit 1
  fi
fi

MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL_PATH}")}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/custom_${MODEL_NAME}}"
RUN_LOG="${RUN_LOG:-${WORK_DIR}/run_custom_model_vllm_eval.log}"

export KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

export GPU_IDS="${GPU_IDS:-0}"
export MODEL_PATHS="${RESOLVED_MODEL_PATH}"
export MODEL_NAMES="${MODEL_NAME}"
export DATASETS
export WORK_DIR
export MODEL_CLASS="${MODEL_CLASS:-Qwen3VLChat}"
if [[ -z "${MODEL_KWARGS_JSON:-}" ]]; then
  MODEL_KWARGS_JSON='{"use_custom_prompt":false,"use_vllm":true,"temperature":0.7,"max_new_tokens":16384,"repetition_penalty":1.0,"presence_penalty":1.5,"top_p":0.8,"top_k":20}'
fi
export MODEL_KWARGS_JSON
export USE_TIKTOK_JUDGE="${USE_TIKTOK_JUDGE:-1}"
export VLMEVAL_REQUIRE_WORKING_JUDGE="${VLMEVAL_REQUIRE_WORKING_JUDGE:-1}"
export API_NPROC="${API_NPROC:-32}"
export RETRY="${RETRY:-6}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-4}"
export JUDGE_API_NPROC="${JUDGE_API_NPROC:-32}"
export JUDGE_RETRY="${JUDGE_RETRY:-6}"
export JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
export TIKTOK_JUDGE_MODEL="${TIKTOK_JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
if [[ -z "${JUDGE_ARGS_JSON:-}" ]]; then
  JUDGE_ARGS_JSON='{"provider":"tiktok_azure"}'
fi
export JUDGE_ARGS_JSON

unset VLMEVAL_MCQ_LLM_ONLY
unset VLMEVAL_MATHVISTA_LLM_ONLY

mkdir -p "${WORK_DIR}"

echo "Custom Qwen3-VL-4B vLLM evaluation"
echo "  model name: ${MODEL_NAME}"
echo "  input path: ${MODEL_PATH}"
echo "  eval path:  ${RESOLVED_MODEL_PATH}"
echo "  datasets:   ${DATASETS}"
echo "  gpu ids:    ${GPU_IDS}"
echo "  work dir:   ${WORK_DIR}"
echo "  log:        ${RUN_LOG}"
echo "  dry run:    ${DRY_RUN:-0}"

python "${REPO_ROOT}/scripts/run_tiktok_llm_judge_batch.py" 2>&1 | tee -a "${RUN_LOG}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1; skipping organize/report refresh."
  exit 0
fi

echo "[step] organize by model"
python "${REPO_ROOT}/tools/organize_curated_by_model.py" 2>&1 | tee -a "${RUN_LOG}"

echo "[step] render experiment report"
python "${REPO_ROOT}/tools/render_experiment_report.py" 2>&1 | tee -a "${RUN_LOG}"

echo "[done] $(date -u +%Y-%m-%dT%H:%M:%SZ)"
