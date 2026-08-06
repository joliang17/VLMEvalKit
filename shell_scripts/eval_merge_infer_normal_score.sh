#!/usr/bin/env bash
# Merge a Qwen3-VL LoRA checkpoint if needed, run VLMEvalKit inference, then
# recompute normal scoring from fresh prediction copies.
#
# Required:
#   MODEL_NAME=your_eval_name
#   MODEL_PATH=/path/to/merged-model
#     or
#   CKPT_PATH=/path/to/lora-or-merged-checkpoint
#
# Common:
#   GPU_IDS=4
#   MAX_NEW_TOKENS=4096        # or 8192
#   DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI
#   BACKGROUND=1
#   bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_merge_infer_normal_score.sh

set -euo pipefail

# The machine has http_proxy/https_proxy/ALL_PROXY set globally but unreachable.
# ALL_PROXY (socks5h://127.0.0.1:1080) is not covered by unsetting just the
# http(s)_proxy pair: litellm/httpx still route through it, the Azure judge
# connection then fails, and MCQ datasets (BLINK/MMStar/MMBench/...) silently
# fall back to VLMEvalKit's own exact-match grading instead of GPT-based
# matching -- same class of bug as the zoombench judge issues, but in
# VLMEvalKit's code, not judge_qwenlm.py. Always unset all of these before
# building a judge client.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export no_proxy="${no_proxy:-localhost,127.0.0.1,::1}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,::1}"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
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

MODEL_NAME="${MODEL_NAME:?MODEL_NAME is required}"
DATASETS="${DATASETS:-BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/${MODEL_NAME}_eval}"
BACKGROUND="${BACKGROUND:-0}"

BASE_REPO_CACHE="${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-2B-Instruct"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${BASE_REPO_CACHE}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"
MERGE_SCRIPT="${MERGE_SCRIPT:-${UNSUP_ROOT}/eval/merge.py}"
MERGE_DTYPE="${MERGE_DTYPE:-bfloat16}"
MERGE_DEVICE_MAP="${MERGE_DEVICE_MAP:-auto}"
MERGE_IF_NEEDED="${MERGE_IF_NEEDED:-1}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
case "${MAX_NEW_TOKENS}" in
  4096|8192) ;;
  *)
    echo "MAX_NEW_TOKENS must be 4096 or 8192. Got: ${MAX_NEW_TOKENS}" >&2
    exit 1
    ;;
esac

TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
API_NPROC="${API_NPROC:-8}"
RETRY="${RETRY:-6}"
REUSE="${REUSE:-1}"
REUSE_AUX="${REUSE_AUX:-all}"

JUDGE="${JUDGE:-gpt-5.4-mini-2026-03-17}"
JUDGE_PROVIDER="${JUDGE_PROVIDER:-tiktok_azure}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-8}"
JUDGE_RETRY="${JUDGE_RETRY:-6}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS-2048}"
KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export KEY_CONF

mkdir -p "${WORK_DIR}/batch_logs"

if [[ "${BACKGROUND}" == "1" ]]; then
  TS="$(date -u +%Y%m%d%H%M%S)"
  LOG_FILE="${WORK_DIR}/batch_logs/${MODEL_NAME}.${DATASETS//,/_}.merge_infer_normal_${TS}.log"
  BACKGROUND=0 setsid bash "$0" > "${LOG_FILE}" 2>&1 < /dev/null &
  echo "pid=$!"
  echo "log=${LOG_FILE}"
  exit 0
fi

resolve_model_path() {
  if [[ -n "${MODEL_PATH:-}" ]]; then
    echo "${MODEL_PATH}"
    return
  fi

  local ckpt="${CKPT_PATH:?Set MODEL_PATH for a merged model or CKPT_PATH for a checkpoint.}"
  if [[ -f "${ckpt}/config.json" ]]; then
    echo "${ckpt}"
    return
  fi

  local merged="${MERGED_PATH:-${ckpt%/}-merged}"
  if [[ "${MERGE_IF_NEEDED}" != "1" ]]; then
    echo "Checkpoint is not merged and MERGE_IF_NEEDED=0: ${ckpt}" >&2
    exit 1
  fi
  if [[ ! -f "${merged}/config.json" ]]; then
    echo "Merging ${ckpt} -> ${merged}" >&2
    python "${MERGE_SCRIPT}" \
      --lora_path "${ckpt}" \
      --base_model "${BASE_MODEL_PATH}" \
      --output_path "${merged}" \
      --dtype "${MERGE_DTYPE}" \
      --device_map "${MERGE_DEVICE_MAP}" >&2
  else
    echo "Using existing merged model: ${merged}" >&2
  fi
  echo "${merged}"
}

MODEL_PATH="$(resolve_model_path)"
if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is invalid: ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${WORK_DIR}/configs" "${WORK_DIR}/normal_scoring"
CONFIG_FILE="${WORK_DIR}/configs/${MODEL_NAME}.json"

python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MODEL_PATH}" \
  "${MAX_NEW_TOKENS}" "${TEMPERATURE}" "${TOP_P}" "${TOP_K}" \
  "${REPETITION_PENALTY}" "${PRESENCE_PENALTY}" "${MIN_PIXELS:-}" "${MAX_PIXELS:-}" <<'PY'
import json
import sys

cfg, name, path, max_new, temp, top_p, top_k, rep, presence, min_px, max_px = sys.argv[1:12]
model_cfg = {
    "class": "Qwen3VLChat",
    "model_path": path,
    "use_custom_prompt": False,
    "use_vllm": True,
    "temperature": float(temp),
    "max_new_tokens": int(max_new),
    "repetition_penalty": float(rep),
    "presence_penalty": float(presence),
    "top_p": float(top_p),
    "top_k": int(top_k),
}
if min_px:
    model_cfg["min_pixels"] = int(min_px)
if max_px:
    model_cfg["max_pixels"] = int(max_px)

with open(cfg, "w", encoding="utf-8") as f:
    json.dump({"model": {name: model_cfg}}, f, indent=2)
PY

read -r -a DATASET_ARGS <<< "${DATASETS//,/ }"
INFER_CMD=(
  /usr/bin/python -u run.py
  --config "${CONFIG_FILE}"
  --data "${DATASET_ARGS[@]}"
  --work-dir "${WORK_DIR}"
  --mode infer
  --api-nproc "${API_NPROC}"
  --retry "${RETRY}"
)
if [[ "${REUSE}" == "1" ]]; then
  INFER_CMD+=(--reuse --reuse-aux "${REUSE_AUX}")
fi

echo "Running merge + infer + normal scoring"
echo "  model_name:       ${MODEL_NAME}"
echo "  model_path:       ${MODEL_PATH}"
echo "  datasets:         ${DATASETS}"
echo "  work_dir:         ${WORK_DIR}"
echo "  config:           ${CONFIG_FILE}"
echo "  cuda devices:     ${CUDA_VISIBLE_DEVICES:-all visible}"
echo "  max_new_tokens:   ${MAX_NEW_TOKENS}"
echo "  temperature:      ${TEMPERATURE}"
echo "  judge:            ${JUDGE} (${JUDGE_PROVIDER}), temp=${JUDGE_TEMPERATURE}, max_tokens=${JUDGE_MAX_TOKENS:-dataset default}"
echo "  key_conf:         ${KEY_CONF}"

"${INFER_CMD[@]}"

latest_prediction() {
  local ds="$1"
  local model_dir="${WORK_DIR}/${MODEL_NAME}"
  local latest=""
  latest="$(find "${model_dir}" -path "*/T*/*_${ds}.xlsx" -name "${MODEL_NAME}_${ds}.xlsx" 2>/dev/null | sort | tail -1 || true)"
  if [[ -z "${latest}" && -f "${model_dir}/${MODEL_NAME}_${ds}.xlsx" ]]; then
    latest="${model_dir}/${MODEL_NAME}_${ds}.xlsx"
  fi
  if [[ -z "${latest}" ]]; then
    echo "Missing prediction for ${ds} under ${model_dir}" >&2
    exit 1
  fi
  echo "${latest}"
}

for ds in "${DATASET_ARGS[@]}"; do
  src="$(latest_prediction "${ds}")"
  pred="${WORK_DIR}/normal_scoring/${MODEL_NAME}_${ds}_normal.xlsx"
  log="${WORK_DIR}/normal_scoring/${MODEL_NAME}_${ds}_normal_${JUDGE}.log"
  cp -f "${src}" "${pred}"
  echo "Normal scoring ${ds}: ${pred}"
  NORMAL_CMD=(
    /usr/bin/python -u tools/run_normal_eval.py
    --dataset "${ds}"
    --prediction-file "${pred}"
    --judge "${JUDGE}"
    --provider "${JUDGE_PROVIDER}"
    --nproc "${JUDGE_API_NPROC}"
    --retry "${JUDGE_RETRY}"
    --timeout "${JUDGE_TIMEOUT}"
    --temperature "${JUDGE_TEMPERATURE}"
    --key-conf "${KEY_CONF}"
  )
  if [[ -n "${JUDGE_MAX_TOKENS}" ]]; then
    NORMAL_CMD+=(--max-tokens "${JUDGE_MAX_TOKENS}")
  fi
  "${NORMAL_CMD[@]}" > "${log}" 2>&1
  perl -0pi -e 's/API Key: [A-Za-z0-9_\-]+/API Key: [REDACTED]/g; s/sk-[A-Za-z0-9_\-]+/[REDACTED]/g' "${log}" || true
  grep 'RESULT_JSON=' "${log}" || true
done

echo "Complete. Normal scoring outputs are under ${WORK_DIR}/normal_scoring"
