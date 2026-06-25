#!/usr/bin/env bash
# High-token-budget dynamic eval (first setting), per user spec.
#   min_pixels=1003520 (1280 tokens*28*28), max_pixels=12845056 (16384 tokens*28*28)
#   use_custom_prompt=false, temperature=0.7, max_new_tokens=16384, top_p=0.8, top_k=20, use_vllm
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CACHE_ROOT="${CACHE_ROOT:-${OPSD_ROOT}/../cache}"
export LMUData="${LMUData:-${CACHE_ROOT}/simple-mmeval/datasets}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH required}"
MODEL_NAME="${MODEL_NAME:?MODEL_NAME required}"
DATASETS="${DATASETS:-VStarBench,MMStar,BLINK,MMBench_DEV_EN}"
WORK_DIR="${WORK_DIR:-outputs_vllm_curated/${MODEL_NAME}_hightoken_eval}"
MIN_PIXELS="${MIN_PIXELS:-1003520}"
MAX_PIXELS="${MAX_PIXELS:-12845056}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"

mkdir -p "${WORK_DIR}"
CONFIG_FILE="${WORK_DIR}/${MODEL_NAME}_config.json"
python - "${CONFIG_FILE}" "${MODEL_NAME}" "${MODEL_PATH}" "${DATASETS}" "${MIN_PIXELS}" "${MAX_PIXELS}" "${MAX_NEW_TOKENS}" "${TEMPERATURE}" "${TOP_P}" "${TOP_K}" <<'PY'
import json, sys
cfg_file, name, path, datasets_csv, min_px, max_px, max_new, temp, top_p, top_k = sys.argv[1:11]
datasets = [x.strip() for x in datasets_csv.split(",") if x.strip()]
config = {
  "model": { name: {
      "class": "Qwen3VLChat",
      "model_path": path,
      "min_pixels": int(min_px),
      "max_pixels": int(max_px),
      "use_custom_prompt": False,
      "enable_thinking": False,
      "max_new_tokens": int(max_new),
      "temperature": float(temp),
      "top_p": float(top_p),
      "top_k": int(top_k),
      "repetition_penalty": 1.0,
      "presence_penalty": 0.0,
      "use_vllm": True,
  }},
  "data": { d: {"class":"ImageMCQDataset","dataset":d} for d in datasets },
}
open(cfg_file,"w").write(json.dumps(config,indent=2))
PY

echo "Running high-token dynamic eval: ${MODEL_NAME}"
echo "  min_pixels=${MIN_PIXELS} max_pixels=${MAX_PIXELS} max_new=${MAX_NEW_TOKENS} temp=${TEMPERATURE}"
python run.py --config "${CONFIG_FILE}" --data ${DATASETS//,/ } --work-dir "${WORK_DIR}" --mode all --use-vllm --reuse
