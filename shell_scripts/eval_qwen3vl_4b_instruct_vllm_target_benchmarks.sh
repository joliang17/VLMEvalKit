#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export USE_TIKTOK_JUDGE="${USE_TIKTOK_JUDGE:-1}"
export MODE="${MODE:-all}"
export JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
export JUDGE_API_NPROC="${JUDGE_API_NPROC:-32}"
export JUDGE_RETRY="${JUDGE_RETRY:-6}"
export JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"

export DATASETS="${DATASETS:-RealWorldQA MMBench_DEV_EN_V11 LogicVista VStarBench HRBench4K HRBench8K}"
export WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl_4b_instruct_vllm_target_benchmarks}"

# Use the normal VLMEvalKit matching/scoring path with LLM judge fallback where
# dataset evaluators need it. Do not inherit LLM-only judging mode.
unset VLMEVAL_MCQ_LLM_ONLY VLMEVAL_MATHVISTA_LLM_ONLY

exec "${REPO_ROOT}/shell_scripts/eval_qwen3vl_4b_instruct_vllm_gpu1.sh" "$@"
