#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-${UNSUP_ROOT}/work_dirs/opsd_vlm/qwen3vl4b_1epochs_lr1e5_bs4_fixteach_aug_open-mm-reasoner-74k@virl39k_8gpu}"
CKPT_ROOT="${CKPT_ROOT:-${TRAIN_RUN_DIR}/Qwen3-VL-4B-Instruct-diagnostics}"
MERGE_SCRIPT="${MERGE_SCRIPT:-${UNSUP_ROOT}/eval/merge.py}"
CKPT_MODE="${CKPT_MODE:-latest}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl4b_trained_ckpts}"
DRY_RUN="${DRY_RUN:-0}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

DATASETS="${DATASETS:-BLINK MMStar}"
DATASETS_CSV="${DATASETS_CSV:-$(python - "${DATASETS}" <<'PY'
import sys

raw = sys.argv[1].replace(',', ' ')
print(','.join(x for x in raw.split() if x))
PY
)}"

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-4B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"

if [[ ! -d "${CKPT_ROOT}" ]]; then
  echo "Checkpoint root not found: ${CKPT_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${MERGE_SCRIPT}" ]]; then
  echo "Merge script not found: ${MERGE_SCRIPT}" >&2
  exit 1
fi

mapfile -t ALL_CKPTS < <(
  find "${CKPT_ROOT}" -maxdepth 1 -type d -name 'checkpoint-*' ! -name '*-merged' -print | sort -V
)

if [[ "${#ALL_CKPTS[@]}" -eq 0 ]]; then
  echo "No checkpoints found under ${CKPT_ROOT}" >&2
  exit 1
fi

SELECTED_CKPTS=()
case "${CKPT_MODE}" in
  latest|largest)
    SELECTED_CKPTS=("${ALL_CKPTS[-1]}")
    ;;
  all)
    SELECTED_CKPTS=("${ALL_CKPTS[@]}")
    ;;
  checkpoint-*)
    SELECTED_CKPTS=("${CKPT_ROOT}/${CKPT_MODE}")
    ;;
  *)
    echo "Unsupported CKPT_MODE=${CKPT_MODE}; use latest, largest, all, or checkpoint-N." >&2
    exit 1
    ;;
esac

if [[ -z "${BASE_MODEL_PATH}" || ! -f "${BASE_MODEL_PATH}/config.json" ]]; then
  echo "Unable to find local Qwen3-VL-4B-Instruct base snapshot under ${BASE_REPO_CACHE}/snapshots" >&2
  echo "Set BASE_MODEL_PATH to a valid base model path." >&2
  exit 1
fi

MODEL_PATH_LIST=()
MODEL_NAME_LIST=()
MERGE_DTYPE="${MERGE_DTYPE:-bfloat16}"
MERGE_DEVICE_MAP="${MERGE_DEVICE_MAP:-auto}"

for ckpt in "${SELECTED_CKPTS[@]}"; do
  if [[ ! -d "${ckpt}" ]]; then
    echo "Selected checkpoint does not exist: ${ckpt}" >&2
    exit 1
  fi
  if [[ ! -f "${ckpt}/adapter_config.json" ]]; then
    echo "Selected checkpoint is not a LoRA adapter checkpoint: ${ckpt}" >&2
    exit 1
  fi

  ckpt_name="$(basename "${ckpt}")"
  step="${ckpt_name#checkpoint-}"
  merged="${ckpt}-merged"

  if [[ -f "${merged}/config.json" ]]; then
    echo "Using existing merged checkpoint: ${merged}"
  else
    echo "Merged checkpoint missing: ${merged}"
    echo "Merge command:"
    echo "  python ${MERGE_SCRIPT} --lora_path ${ckpt} --base_model ${BASE_MODEL_PATH} --output_path ${merged} --dtype ${MERGE_DTYPE} --device_map ${MERGE_DEVICE_MAP}"
    if [[ "${DRY_RUN}" != "1" ]]; then
      python "${MERGE_SCRIPT}" \
        --lora_path "${ckpt}" \
        --base_model "${BASE_MODEL_PATH}" \
        --output_path "${merged}" \
        --dtype "${MERGE_DTYPE}" \
        --device_map "${MERGE_DEVICE_MAP}"
    fi
  fi

  if [[ "${DRY_RUN}" != "1" && ! -f "${merged}/config.json" ]]; then
    echo "Merged checkpoint is missing config.json after merge: ${merged}" >&2
    exit 1
  fi

  MODEL_PATH_LIST+=("${merged}")
  MODEL_NAME_LIST+=("qwen3vl4b_trained_ckpt${step}")
done

MODEL_PATHS_CSV="$(
  IFS=,
  echo "${MODEL_PATH_LIST[*]}"
)"
MODEL_NAMES_CSV="$(
  IFS=,
  echo "${MODEL_NAME_LIST[*]}"
)"

export MODEL_PATHS="${MODEL_PATHS_CSV}"
export MODEL_NAMES="${MODEL_NAMES_CSV}"
export DATASETS="${DATASETS_CSV}"
export WORK_DIR
export DRY_RUN
export MODEL_CLASS="${MODEL_CLASS:-Qwen3VLChat}"
export MODEL_KWARGS_JSON="${MODEL_KWARGS_JSON:-{\"use_custom_prompt\":false,\"use_vllm\":true,\"temperature\":0.7,\"max_new_tokens\":16384,\"repetition_penalty\":1.0,\"presence_penalty\":1.5,\"top_p\":0.8,\"top_k\":20}}"

echo "Evaluation setup"
echo "  checkpoint mode: ${CKPT_MODE}"
echo "  checkpoint root: ${CKPT_ROOT}"
echo "  base model:      ${BASE_MODEL_PATH}"
echo "  datasets:        ${DATASETS}"
echo "  model names:     ${MODEL_NAMES_CSV}"
echo "  model paths:     ${MODEL_PATHS_CSV}"
echo "  work dir:        ${WORK_DIR}"
echo "  dry run:         ${DRY_RUN}"

python "${REPO_ROOT}/scripts/run_tiktok_llm_judge_batch.py"

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
