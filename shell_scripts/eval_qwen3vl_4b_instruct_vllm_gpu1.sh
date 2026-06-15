#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"

MODEL="${MODEL:-Qwen3-VL-4B-Instruct}"
DATASETS="${DATASETS:-BLINK MMStar}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl_4b_instruct_vllm_gpu1}"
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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

if [[ -f "${KEY_CONF}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${KEY_CONF}"
  set +a
fi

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

CMD=(
  python run.py
  --model "${MODEL}"
  --data ${DATASETS}
  --work-dir "${WORK_DIR}"
  --mode "${MODE}"
  --reuse
  "${JUDGE_ARGS[@]}"
  "$@"
)

echo "Running Qwen3-VL-4B-Instruct with VLLM"
echo "  model:     ${MODEL}"
echo "  gpu:       ${CUDA_VISIBLE_DEVICES}"
echo "  datasets:  ${DATASETS}"
echo "  mode:      ${MODE}"
echo "  work dir:  ${WORK_DIR}"
echo "  judge:     $([[ ${#JUDGE_ARGS[@]} -gt 0 ]] && echo "${JUDGE_MODEL}" || echo "default/disabled")"
echo "  cache:     ${CACHE_ROOT}"
echo "  command:   ${CMD[*]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

mkdir -p "${WORK_DIR}"
"${CMD[@]}"

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
