#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-$(cd "${OPSD_ROOT}/.." && pwd)/cache}"

MODEL_NAME="${MODEL_NAME:-qwen3vl4b_tcsci_token_diag_no_thinking_ckpt550}"
MODEL_PATH="${MODEL_PATH:-${OPSD_ROOT}/unsup-opsd/work_dirs/opsd_vlm/teacher_correct_student_incorrect/qwen3vl4b_token_diag_no_thinking/Qwen3-VL-4B-Instruct-tcsci-token-diagnostics-no-thinking/checkpoint-550-merged}"
DATASETS="${DATASETS:-RealWorldQA,ScienceQA_VAL,HRBench4K,HRBench8K,MathVerse_MINI,MMMU_Pro_10c,MMMU_DEV_VAL,DynaMath,WeMath}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl4b_tcsci550_target_benchmarks_gpu6}"

export GPU_IDS="${GPU_IDS:-6}"
export KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

export MODEL_PATHS="${MODEL_PATH}"
export MODEL_NAMES="${MODEL_NAME}"
export DATASETS
export WORK_DIR
export MODEL_CLASS="${MODEL_CLASS:-Qwen3VLChat}"
export MODEL_KWARGS_JSON="${MODEL_KWARGS_JSON:-{\"use_custom_prompt\":false,\"use_vllm\":true,\"temperature\":0.7,\"max_new_tokens\":16384,\"repetition_penalty\":1.0,\"presence_penalty\":1.5,\"top_p\":0.8,\"top_k\":20}}"
export USE_TIKTOK_JUDGE="${USE_TIKTOK_JUDGE:-1}"
export VLMEVAL_REQUIRE_WORKING_JUDGE="${VLMEVAL_REQUIRE_WORKING_JUDGE:-1}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-1}"
export API_NPROC="${API_NPROC:-32}"
export RETRY="${RETRY:-6}"
export JUDGE_API_NPROC="${JUDGE_API_NPROC:-32}"
export JUDGE_RETRY="${JUDGE_RETRY:-6}"
export JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
export TIKTOK_JUDGE_MODEL="${TIKTOK_JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
export JUDGE_ARGS_JSON="${JUDGE_ARGS_JSON:-{\"provider\":\"tiktok_azure\"}}"

unset VLMEVAL_MCQ_LLM_ONLY
unset VLMEVAL_MATHVISTA_LLM_ONLY

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Merged model not found: ${MODEL_PATH}" >&2
  exit 1
fi

echo "Qwen3-VL-4B TCSCI ckpt550 vLLM evaluation"
echo "  model name:    ${MODEL_NAME}"
echo "  model path:    ${MODEL_PATH}"
echo "  datasets:      ${DATASETS}"
echo "  gpu ids:       ${GPU_IDS}"
echo "  work dir:      ${WORK_DIR}"
echo "  LMUData:       ${LMUData}"
echo "  dry run:       ${DRY_RUN:-0}"

if [[ "${DRY_RUN:-0}" != "1" && "${SKIP_PREDOWNLOAD:-0}" != "1" ]]; then
  python - <<'PY'
import os
from vlmeval.dataset import build_dataset

datasets = [item.strip() for item in os.environ["DATASETS"].replace(",", " ").split() if item.strip()]
print(f"Predownloading/checking {len(datasets)} datasets into LMUData={os.environ.get('LMUData')}", flush=True)
for dataset in datasets:
    print(f"[predownload] {dataset}", flush=True)
    build_dataset(dataset)
print("[predownload] complete", flush=True)
PY
fi

if [[ "${PREDOWNLOAD_ONLY:-0}" == "1" ]]; then
  echo "PREDOWNLOAD_ONLY=1; skipping evaluation launch."
  exit 0
fi

python "${REPO_ROOT}/scripts/run_tiktok_llm_judge_batch.py"
