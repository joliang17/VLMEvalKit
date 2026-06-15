#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-$(cd "${OPSD_ROOT}/.." && pwd)/cache}"

export KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export DATASETS="${DATASETS:-BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI,LogicVista,CV-Bench-2D,CV-Bench-3D}"
export WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl4b_ckpt152like_qgen_vllm_4gpu_matrix}"
export STOP_EXISTING="${STOP_EXISTING:-1}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-4}"
export API_NPROC="${API_NPROC:-32}"
export RETRY="${RETRY:-6}"
export JUDGE_API_NPROC="${JUDGE_API_NPROC:-32}"
export JUDGE_RETRY="${JUDGE_RETRY:-6}"
export JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
export TIKTOK_JUDGE_MODEL="${TIKTOK_JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
export JUDGE_ARGS_JSON="${JUDGE_ARGS_JSON:-{\"provider\":\"tiktok_azure\"}}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

unset VLMEVAL_MCQ_LLM_ONLY
unset VLMEVAL_MATHVISTA_LLM_ONLY

echo "Running Qwen3-VL-4B vLLM evaluation matrix"
echo "  GPUs:          ${GPU_IDS}"
echo "  datasets:      ${DATASETS}"
echo "  work dir:      ${WORK_DIR}"
echo "  stop existing: ${STOP_EXISTING}"
echo "  dry run:       ${DRY_RUN:-0}"

python "${REPO_ROOT}/scripts/run_qwen3vl4b_vllm_eval_matrix.py" "$@"
