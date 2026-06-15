#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL="${MODEL:-Qwen3-VL-4B-Instruct}"
DATASET="${DATASET:-BLINK MMStar}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl_4b_baseline}"
MODE="${MODE:-all}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l)}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-}"
CONFIG_FILE="${CONFIG_FILE:-}"
read -r -a DATASET_ARGS <<< "${DATASET}"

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


echo "Running ${MODEL} on ${DATASET}"
echo "Cache root: ${CACHE_ROOT}"
echo "LMUData: ${LMUData}"
echo "HF_HUB_CACHE: ${HF_HUB_CACHE}"
echo "Model snapshot: ${MODEL_SNAPSHOT}"
echo "Config: ${CONFIG_FILE}"
echo "Work dir: ${WORK_DIR}"
echo "Processes: ${NPROC_PER_NODE}"
echo "MASTER_PORT: ${MASTER_PORT}"

torchrun --nproc-per-node="${NPROC_PER_NODE}" --master-port="${MASTER_PORT}" run.py \
  --model "${MODEL}" \
  --data "${DATASET_ARGS[@]}" \
  --work-dir "${WORK_DIR}" \
  --mode "${MODE}" \
  --reuse \
  "$@"

python "${REPO_ROOT}/tools/organize_curated_by_model.py"
python "${REPO_ROOT}/tools/render_experiment_report.py"
