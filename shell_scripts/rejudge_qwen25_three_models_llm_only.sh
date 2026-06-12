#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CACHE_ROOT="${CACHE_ROOT:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/cache}"
KEY_CONF="${KEY_CONF:-/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/config/key.conf}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"
PROVIDER="${PROVIDER:-tiktok_azure}"
NPROC="${NPROC:-32}"
RETRY="${RETRY:-6}"
TIMEOUT="${TIMEOUT:-600}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/llm_only_qwen25_three_models}"
DRY_RUN="${DRY_RUN:-0}"

export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_ROOT}/transformers}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_ROOT}/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_ROOT}/xet}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export KEY_CONF
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""

if [[ -f "${KEY_CONF}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${KEY_CONF}"
  set +a
fi

run_one() {
  local label="$1" dataset="$2" src="$3"
  local outdir="${OUT_ROOT}/${label}/${dataset}"
  local dest="${outdir}/$(basename "${src}" .xlsx)_llm_only.xlsx"
  local log="${outdir}/eval.log"
  if [[ ! -f "${src}" ]]; then
    echo "Missing prediction file: ${src}" >&2
    return 1
  fi
  echo "Rejudge ${label} ${dataset}"
  echo "  src:  ${src}"
  echo "  dest: ${dest}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  mkdir -p "${outdir}"
  cp "${src}" "${dest}"
  stdbuf -oL -eL python "${REPO_ROOT}/tools/run_llm_only_eval.py" \
    --dataset "${dataset}" \
    --prediction-file "${dest}" \
    --judge "${JUDGE_MODEL}" \
    --provider "${PROVIDER}" \
    --nproc "${NPROC}" \
    --retry "${RETRY}" \
    --timeout "${TIMEOUT}" 2>&1 | tee "${log}"
}

run_one baseline BLINK outputs/Qwen2.5-VL-3B-Instruct/T20260604-213235/Qwen2.5-VL-3B-Instruct_BLINK.xlsx
run_one baseline MMStar outputs/Qwen2.5-VL-3B-Instruct/T20260604-213235/Qwen2.5-VL-3B-Instruct_MMStar.xlsx
run_one ckpt469 BLINK outputs/qwen25vl3b_ckpt469_merged/qwen25vl3b_ckpt469_merged/T20260604-224733/qwen25vl3b_ckpt469_merged_BLINK.xlsx
run_one ckpt469 MMStar outputs/qwen25vl3b_ckpt469_merged/qwen25vl3b_ckpt469_merged/T20260604-224733/qwen25vl3b_ckpt469_merged_MMStar.xlsx
run_one qgen300 BLINK outputs/qwen25vl3b_qgen_ckpt300_vllm_gpu3/qwen25vl3b_qgen_ckpt300/T20260610-022616/qwen25vl3b_qgen_ckpt300_BLINK.xlsx
run_one qgen300 MMStar outputs/qwen25vl3b_qgen_ckpt300_vllm_gpu3/qwen25vl3b_qgen_ckpt300/T20260610-022616/qwen25vl3b_qgen_ckpt300_MMStar.xlsx
