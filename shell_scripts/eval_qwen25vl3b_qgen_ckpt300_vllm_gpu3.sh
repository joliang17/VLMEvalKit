#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CACHE_ROOT="${CACHE_ROOT:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/cache}"
UNSUP_ROOT="${UNSUP_ROOT:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/unsup-opsd}"
KEY_CONF="${KEY_CONF:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/config/key.conf}"

CKPT_PATH="${CKPT_PATH:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/qgen_opsd/work_dirs/qgen_opsd_vlm/qwen25vl3b_qgen_mix_virl39k_full/qwen25vl3b_qgen_mix_virl39k/checkpoint-300}"
MERGED_MODEL_PATH="${MERGED_MODEL_PATH:-${CKPT_PATH}-merged}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/cache/transformers/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3}"
MERGE_SCRIPT="${MERGE_SCRIPT:-${UNSUP_ROOT}/eval/merge.py}"
MERGE_DTYPE="${MERGE_DTYPE:-bfloat16}"
MERGE_DEVICE_MAP="${MERGE_DEVICE_MAP:-auto}"
SKIP_MERGE="${SKIP_MERGE:-0}"

MODEL_NAME="${MODEL_NAME:-qwen25vl3b_qgen_ckpt300}"
MODEL_CLASS="${MODEL_CLASS:-Qwen2VLChat}"
DATASETS="${DATASETS:-BLINK MMStar}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs/qwen25vl3b_qgen_ckpt300_vllm_gpu3}"
MODE="${MODE:-all}"
DRY_RUN="${DRY_RUN:-0}"

USE_TIKTOK_JUDGE="${USE_TIKTOK_JUDGE:-1}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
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
export KEY_CONF
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

if [[ -f "${KEY_CONF}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${KEY_CONF}"
  set +a
fi

if [[ ! -f "${CKPT_PATH}/adapter_config.json" ]]; then
  echo "Missing adapter checkpoint at ${CKPT_PATH}" >&2
  exit 1
fi

if [[ ! -f "${BASE_MODEL_PATH}/config.json" ]]; then
  echo "Base model is missing config.json: ${BASE_MODEL_PATH}" >&2
  exit 1
fi

if [[ ! -f "${MERGE_SCRIPT}" ]]; then
  echo "Merge script not found: ${MERGE_SCRIPT}" >&2
  exit 1
fi

DATASETS_NORMALIZED="${DATASETS//,/ }"
# shellcheck disable=SC2206
DATASET_ARGS=(${DATASETS_NORMALIZED})
if [[ "${#DATASET_ARGS[@]}" -eq 0 ]]; then
  echo "DATASETS is empty" >&2
  exit 1
fi

CONFIG_DIR="${WORK_DIR}/configs"
CONFIG_FILE="${CONFIG_DIR}/${MODEL_NAME}.json"

JUDGE_ARGS=()
if [[ "${USE_TIKTOK_JUDGE}" == "1" && "${MODE}" != "infer" ]]; then
  JUDGE_ARGS=(
    --judge "${JUDGE_MODEL}"
    --judge-args '{"provider":"tiktok_azure"}'
    --judge-api-nproc "${JUDGE_API_NPROC}"
    --judge-retry "${JUDGE_RETRY}"
    --judge-timeout "${JUDGE_TIMEOUT}"
  )
fi

RUN_CMD=(
  python run.py
  --config "${CONFIG_FILE}"
  --data "${DATASET_ARGS[@]}"
  --work-dir "${WORK_DIR}"
  --mode "${MODE}"
  --reuse
  "${JUDGE_ARGS[@]}"
  "$@"
)

echo "Running Qwen2.5-VL-3B QGen checkpoint with VLLM"
echo "  checkpoint: ${CKPT_PATH}"
echo "  merged:     ${MERGED_MODEL_PATH}"
echo "  base:       ${BASE_MODEL_PATH}"
echo "  gpu:        ${CUDA_VISIBLE_DEVICES}"
echo "  datasets:   ${DATASET_ARGS[*]}"
echo "  mode:       ${MODE}"
echo "  work dir:   ${WORK_DIR}"
echo "  config:     ${CONFIG_FILE}"
echo "  judge:      $([[ ${#JUDGE_ARGS[@]} -gt 0 ]] && echo "${JUDGE_MODEL}" || echo "default/disabled")"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "  merge cmd:  python ${MERGE_SCRIPT} --lora_path ${CKPT_PATH} --base_model ${BASE_MODEL_PATH} --output_path ${MERGED_MODEL_PATH} --dtype ${MERGE_DTYPE} --device_map ${MERGE_DEVICE_MAP}"
  echo "  run cmd:    ${RUN_CMD[*]}"
  exit 0
fi

if [[ "${SKIP_MERGE}" != "1" && ! -f "${MERGED_MODEL_PATH}/config.json" ]]; then
  echo "Merging LoRA checkpoint"
  python "${MERGE_SCRIPT}" \
    --lora_path "${CKPT_PATH}" \
    --base_model "${BASE_MODEL_PATH}" \
    --output_path "${MERGED_MODEL_PATH}" \
    --dtype "${MERGE_DTYPE}" \
    --device_map "${MERGE_DEVICE_MAP}"
else
  echo "Using existing merged model: ${MERGED_MODEL_PATH}"
fi

if [[ ! -f "${MERGED_MODEL_PATH}/config.json" ]]; then
  echo "Merged model is missing config.json: ${MERGED_MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${CONFIG_DIR}"
python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MODEL_CLASS}" "${MERGED_MODEL_PATH}" <<'PY'
import json
import sys

config_file, model_name, model_class, model_path = sys.argv[1:5]
config = {
    "model": {
        model_name: {
            "class": model_class,
            "model_path": model_path,
            "min_pixels": 1280 * 28 * 28,
            "max_pixels": 16384 * 28 * 28,
            "use_custom_prompt": False,
            "use_vllm": True,
        }
    }
}
with open(config_file, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
PY

echo "  run cmd:    ${RUN_CMD[*]}"
"${RUN_CMD[@]}"
