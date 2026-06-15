#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"

MODEL="${MODEL:-Qwen3-VL-4B-Instruct}"
DATASETS="${DATASETS:-BLINK MMStar}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl_4b_instruct}"
MODE="${MODE:-all}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"

if [[ -f "${KEY_CONF}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${KEY_CONF}"
  set +a
fi

if [[ "${NPROC_PER_NODE}" -lt 1 ]]; then
  NPROC_PER_NODE=1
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

mkdir -p "${WORK_DIR}"

echo "Running VLMEvalKit"
echo "  model:     ${MODEL}"
echo "  datasets:  ${DATASETS}"
echo "  mode:      ${MODE}"
echo "  work dir:  ${WORK_DIR}"
echo "  processes: ${NPROC_PER_NODE}"
echo "  judge:     $([[ ${#JUDGE_ARGS[@]} -gt 0 ]] && echo "${JUDGE_MODEL}" || echo "default/disabled")"
echo "  cache:     ${CACHE_ROOT}"

torchrun --nproc-per-node="${NPROC_PER_NODE}" --master-port="${MASTER_PORT}" run.py \
  --model "${MODEL}" \
  --data ${DATASETS} \
  --work-dir "${WORK_DIR}" \
  --mode "${MODE}" \
  --reuse \
  "${JUDGE_ARGS[@]}" \
  "$@"

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
