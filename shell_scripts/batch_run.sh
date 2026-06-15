#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
SETUP_ENV="${SETUP_ENV:-${OPSD_ROOT}/../trail_setup/setup_cache_env.sh}"
if [[ -f "${SETUP_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${SETUP_ENV}"
fi

export CKPT_MODE="${CKPT_MODE:-latest}"
export DATASETS="${DATASETS:-BLINK MMStar}"
export WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_vllm_curated/qwen3vl4b_trained_${CKPT_MODE}}"

echo "Batch evaluation"
echo "  checkpoint mode: ${CKPT_MODE}"
echo "  datasets:        ${DATASETS}"
echo "  work dir:        ${WORK_DIR}"
echo "  dry run:         ${DRY_RUN:-0}"

"${REPO_ROOT}/shell_scripts/eval_qwen3vl4b_trained_ckpts.sh" "$@"
