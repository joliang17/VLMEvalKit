#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
CKPT_PATH="${CKPT_PATH:-${UNSUP_ROOT}/work_dirs/opsd_vlm/qwen25vl3b_1epochs_lr1e5_bs2_acc4_maxlen4096_fixteach_aug_open-mm-finereason-40k/Qwen2.5-VL-3B-Instruct/checkpoint-469}"
MERGED_MODEL_PATH="${MERGED_MODEL_PATH:-${CKPT_PATH}-merged}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen25vl3b_ckpt469_blink_mmstar}"
MODEL_NAME="${MODEL_NAME:-qwen25vl3b_ckpt469_merged}"
DATASETS="${DATASETS:-BLINK,MMStar}"
MODE="${MODE:-all}"
SKIP_MERGE="${SKIP_MERGE:-0}"
MERGE_DTYPE="${MERGE_DTYPE:-bfloat16}"
MERGE_DEVICE_MAP="${MERGE_DEVICE_MAP:-auto}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l)}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen2.5-VL-3B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)}"

if [[ "${NPROC_PER_NODE}" -lt 1 ]]; then
  NPROC_PER_NODE=1
fi

if [[ ! -f "${CKPT_PATH}/adapter_config.json" ]]; then
  echo "Missing adapter checkpoint at ${CKPT_PATH}" >&2
  exit 1
fi

if [[ -z "${BASE_MODEL_PATH}" || ! -f "${BASE_MODEL_PATH}/config.json" ]]; then
  echo "Unable to find local Qwen2.5-VL-3B base snapshot under ${BASE_REPO_CACHE}/snapshots" >&2
  exit 1
fi

if [[ "${SKIP_MERGE}" != "1" && ! -f "${MERGED_MODEL_PATH}/config.json" ]]; then
  echo "Merging LoRA checkpoint"
  echo "  adapter: ${CKPT_PATH}"
  echo "  base:    ${BASE_MODEL_PATH}"
  echo "  output:  ${MERGED_MODEL_PATH}"
  python "${UNSUP_ROOT}/eval/merge.py" \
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
CONFIG_FILE="${WORK_DIR}/qwen25vl3b_ckpt469_blink_mmstar_config.json"
python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MERGED_MODEL_PATH}" "${DATASETS}" <<'PY'
import json
import sys

config_file, model_name, model_path, datasets_csv = sys.argv[1:5]
datasets = [x.strip() for x in datasets_csv.split(",") if x.strip()]
if not datasets:
    raise SystemExit("DATASETS is empty")

config = {
    "model": {
        model_name: {
            "class": "Qwen2VLChat",
            "model_path": model_path,
            "min_pixels": 1280 * 28 * 28,
            "max_pixels": 16384 * 28 * 28,
            "use_custom_prompt": False,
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

echo "Running VLMEvalKit"
echo "  datasets: ${DATASETS}"
echo "  model:    ${MERGED_MODEL_PATH}"
echo "  work dir: ${WORK_DIR}"
echo "  config:   ${CONFIG_FILE}"
echo "  nproc:    ${NPROC_PER_NODE}"

torchrun --nproc-per-node="${NPROC_PER_NODE}" --master-port="${MASTER_PORT}" run.py \
  --config "${CONFIG_FILE}" \
  --work-dir "${WORK_DIR}" \
  --mode "${MODE}" \
  --reuse \
  "$@"

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
