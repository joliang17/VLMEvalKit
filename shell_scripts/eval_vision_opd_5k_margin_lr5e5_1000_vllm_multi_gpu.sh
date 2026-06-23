#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
UNSUP_ROOT="${UNSUP_ROOT:-${OPSD_ROOT}/unsup-opsd}"
KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"

CKPT_PATH="${CKPT_PATH:-${UNSUP_ROOT}/outputs/plan_v5/external_answer_logit_kd/vision_opd_5k_margin_lr5e5_1000/adapter}"
MODEL_NAME="${MODEL_NAME:-qwen3vl2b_vision_opd_5k_margin_lr5e5_1000}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/${MODEL_NAME}_vllm_multi_gpu}"

DATASETS="${DATASETS:-BLINK MMStar MMBench_DEV_EN VStarBench MathVista_MINI LogicVista CV-Bench-2D CV-Bench-3D RealWorldQA MMMU_DEV_VAL SEEDBench2_Plus}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
API_NPROC="${API_NPROC:-16}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-16}"
JUDGE_RETRY="${JUDGE_RETRY:-6}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
TIKTOK_JUDGE_MODEL="${TIKTOK_JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
MERGE_SCRIPT="${MERGE_SCRIPT:-${UNSUP_ROOT}/eval/merge.py}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(find "${CACHE_ROOT}/transformers/models--Qwen--Qwen3-VL-2B-Instruct/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)}"
DRY_RUN="${DRY_RUN:-0}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export KEY_CONF

if [[ ! -d "${CKPT_PATH}" ]]; then
  echo "Checkpoint path not found: ${CKPT_PATH}" >&2
  exit 1
fi

if [[ ! -f "${MERGE_SCRIPT}" ]]; then
  echo "Merge script not found: ${MERGE_SCRIPT}" >&2
  exit 1
fi

if [[ -f "${KEY_CONF}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${KEY_CONF}"
  set +a
fi

MODEL_KWARGS_JSON="${MODEL_KWARGS_JSON:-{\"use_custom_prompt\":false,\"use_vllm\":true,\"temperature\":0.0,\"top_p\":1.0,\"top_k\":-1,\"presence_penalty\":0.0,\"max_new_tokens\":4096,\"enforce_eager\":true}}"

echo "Vision-OPD VLLM evaluation"
echo "  model:      ${MODEL_NAME}"
echo "  ckpt:       ${CKPT_PATH}"
echo "  base:       ${BASE_MODEL_PATH}"
echo "  datasets:   ${DATASETS}"
echo "  gpus:       ${GPU_IDS}"
echo "  work dir:   ${WORK_DIR}"
echo "  dry run:    ${DRY_RUN}"

mkdir -p "${WORK_DIR}"

CUSTOM_CKPT_PATH="${CKPT_PATH}" \
CUSTOM_MODEL_NAME="${MODEL_NAME}" \
WORK_DIR="${WORK_DIR}" \
DATASETS="${DATASETS}" \
GPU_IDS="${GPU_IDS}" \
BASE_MODEL_PATH="${BASE_MODEL_PATH}" \
MERGE_SCRIPT="${MERGE_SCRIPT}" \
MODEL_KWARGS_JSON="${MODEL_KWARGS_JSON}" \
API_NPROC="${API_NPROC}" \
JUDGE_API_NPROC="${JUDGE_API_NPROC}" \
JUDGE_RETRY="${JUDGE_RETRY}" \
JUDGE_TIMEOUT="${JUDGE_TIMEOUT}" \
TIKTOK_JUDGE_MODEL="${TIKTOK_JUDGE_MODEL}" \
DRY_RUN="${DRY_RUN}" \
python scripts/run_qwen3vl4b_vllm_eval_matrix.py

