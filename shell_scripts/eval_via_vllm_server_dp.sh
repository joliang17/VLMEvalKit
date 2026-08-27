#!/usr/bin/env bash
# High-SM-utilization eval: serve the model with vLLM's OpenAI endpoint, then
# drive VLMEvalKit through its API model class (GPT4V / is_api=True) so the
# concurrent infer_data_api path submits many requests at once -> vLLM
# continuous batching keeps the GPU busy.
#
# Datasets and normal scoring are unchanged vs the offline path.
#
# Usage:
#   STEP=300 \
#   MODEL_PATH=/mnt/.../grpo_vanilla_qwen3vl4b_3ep/global_step_300 \
#   MODEL_NAME=grpo_vanilla_qwen3vl4b_3ep_step300 \
#   DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI,HRBench4K,HRBench8K \
#   GPU_IDS=0 bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/eval_via_vllm_server.sh
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"

# ---- required ----
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the merged model dir (with config.json)}"
MODEL_NAME="${MODEL_NAME:?Set MODEL_NAME}"
DATASETS="${DATASETS:-BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI,HRBench4K,HRBench8K}"

# ---- serving knobs (this is what raises SM utilization) ----
GPU_IDS="${GPU_IDS:-0}"                       # one 4B replica fits on 1 GPU; use TP only if needed
PORT="${PORT:-8222}"                          # override if this port is taken on a shared box
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"           # in-flight sequences vLLM will batch
GPU_UTIL="${GPU_UTIL:-0.9}"
LIMIT_IMG="${LIMIT_IMG:-10}"                  # max images per prompt
LIMIT_VIDEO="${LIMIT_VIDEO:-0}"               # 0 keeps the legacy image-only serving contract
TP_SIZE="${TP_SIZE:-1}"                       # 4B -> 1; bump only if OOM
API_NPROC="${API_NPROC:-256}"                 # client-side concurrency (should be >= MAX_NUM_SEQS)

# ---- sampling (match temp0/4096 setting) ----
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
# lower than the offline path's default: this is concurrent+local, so a
# hung retry is expensive (RETRY x TIMEOUT can stall the whole batch)
RETRY="${RETRY:-2}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"
# Video wrappers opt into a single recovery pass.  VLMEvalKit's existing resume
# path retains completed rows and resubmits API-failure sentinels; we invoke it
# at low concurrency with a timeout scaled to the worst-case generation budget.
AUTO_RECOVER_FAILED="${AUTO_RECOVER_FAILED:-0}"
RECOVERY_API_NPROC="${RECOVERY_API_NPROC:-8}"
EXPECTED_MIN_DECODE_TPS="${EXPECTED_MIN_DECODE_TPS:-1}"
[[ "$EXPECTED_MIN_DECODE_TPS" =~ ^[1-9][0-9]*$ ]] || {
  echo "EXPECTED_MIN_DECODE_TPS must be a positive integer" >&2
  exit 64
}
RECOVERY_REQUEST_TIMEOUT="${RECOVERY_REQUEST_TIMEOUT:-$((REQUEST_TIMEOUT + MAX_NEW_TOKENS / EXPECTED_MIN_DECODE_TPS))}"

# this eval is local-only; a proxy in the environment will intercept
# 127.0.0.1 traffic and turn every request into an empty/garbage response.
# Save the original proxy vars first: the judge/normal-scoring stage below
# needs real outbound internet, and on this box that REQUIRES the proxy to
# be set (unsetting it does not just break through a no_proxy exception --
# it makes the network genuinely unreachable). Restored before step 5.
_SAVED_HTTP_PROXY="${http_proxy:-}"; _SAVED_HTTPS_PROXY="${https_proxy:-}"
_SAVED_ALL_PROXY="${all_proxy:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
export no_proxy="127.0.0.1,localhost,0.0.0.0" NO_PROXY="127.0.0.1,localhost,0.0.0.0"

# avoid silently colliding with another job's server on a shared box:
# vLLM only warns and exits if the port is taken, it doesn't error loudly
if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
  exec 3>&-
  echo "[serve] port ${PORT} is already in use; set PORT=<free-port> and retry" >&2
  exit 1
fi

# ---- normal scoring (judge) ----
SCORE="${SCORE:-1}"                            # set 0 to stop after inference
OPSD_ROOT="${OPSD_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
# ~/LMUData (VLMEvalKit's default dataset cache) lives on the pod's local
# overlay filesystem, not the shared NAS -- it empties on every pod
# reschedule/restart, forcing a re-download (and re-hitting the proxy TLS
# cert issue, see docs/queued_experiments_20260713.md). Point it at the
# shared, persistent project cache instead. This script can be invoked
# directly (not just via eval_model_temp0_4096.sh), so it needs its own copy
# of this export rather than relying on the caller having set it.
export LMUData="${LMUData:-${OPSD_ROOT}/../cache/LMUData}"
mkdir -p "${LMUData}"
JUDGE="${JUDGE:-gpt-5.4-mini-2026-03-17}"
JUDGE_PROVIDER="${JUDGE_PROVIDER:-tiktok_azure}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-8}"
JUDGE_RETRY="${JUDGE_RETRY:-6}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-600}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-}"
KEY_CONF="${KEY_CONF:-${OPSD_ROOT}/config/key.conf}"
export KEY_CONF

SERVED_NAME="${SERVED_NAME:-${MODEL_NAME}}"
API_BASE="http://127.0.0.1:${PORT}/v1"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs_api_server/${MODEL_NAME}_eval}"
mkdir -p "${WORK_DIR}/configs" "${WORK_DIR}/serve_logs"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---------------------------------------------------------------------------
# 1) Launch the vLLM OpenAI-compatible server
# ---------------------------------------------------------------------------
SERVE_LOG="${WORK_DIR}/serve_logs/vllm_${MODEL_NAME}_$(date -u +%Y%m%d%H%M%S).log"
echo "[serve] starting vLLM server on GPU=${GPU_IDS} port=${PORT} tp=${TP_SIZE}"
echo "[serve] log: ${SERVE_LOG}"
# DP variant: --data-parallel-size spreads N single-GPU engines behind one endpoint
# (2B model -> TP is wasteful, DP scales prefill throughput ~linearly for the 73k-token
# fps2 prompts). New file rather than an edit: the original is being streamed by running
# mlx jobs and editing it in place kills them (bash streams scripts).
DP_SIZE="${DP_SIZE:-1}"
MM_LIMITS="{\"image\": ${LIMIT_IMG}}"
if (( LIMIT_VIDEO > 0 )); then
  MM_LIMITS="{\"image\": ${LIMIT_IMG}, \"video\": ${LIMIT_VIDEO}}"
fi
SERVE_EXTRA_ARGS=()
[[ -n "${MAX_MODEL_LEN:-}" ]] && SERVE_EXTRA_ARGS+=(--max-model-len "${MAX_MODEL_LEN}")
[[ -n "${ALLOWED_LOCAL_MEDIA_PATH:-}" ]] && SERVE_EXTRA_ARGS+=(--allowed-local-media-path "${ALLOWED_LOCAL_MEDIA_PATH}")
[[ -n "${MEDIA_IO_KWARGS:-}" ]] && SERVE_EXTRA_ARGS+=(--media-io-kwargs "${MEDIA_IO_KWARGS}")
[[ -n "${MM_PROCESSOR_KWARGS:-}" ]] && SERVE_EXTRA_ARGS+=(--mm-processor-kwargs "${MM_PROCESSOR_KWARGS}")
[[ "${SKIP_MM_PROFILING:-0}" == 1 ]] && SERVE_EXTRA_ARGS+=(--skip-mm-profiling)
vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --port "${PORT}" \
  --data-parallel-size "${DP_SIZE}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --limit-mm-per-prompt "${MM_LIMITS}" \
  "${SERVE_EXTRA_ARGS[@]}" \
  ${SERVE_CHAT_TEMPLATE:+--chat-template "${SERVE_CHAT_TEMPLATE}"} \
  --trust-remote-code \
  > "${SERVE_LOG}" 2>&1 &
SERVE_PID=$!
SERVE_STARTTIME="$(awk '{ print $22; exit }' "/proc/${SERVE_PID}/stat" 2>/dev/null || true)"
cleanup() {
  local descendants="" frontier="" next_frontier="" engine_records=""
  local pid ppid comm cmdline start record expected_start i
  local port_hex inodes inode fd_target listener_pids=""

  same_process() {
    local check_pid="$1" check_start="$2" observed_start=""
    observed_start="$(awk '{ print $22; exit }' "/proc/${check_pid}/stat" 2>/dev/null || true)"
    [[ -n "${check_start}" && "${observed_start}" == "${check_start}" ]]
  }

  echo "[serve] stopping vLLM (pid=${SERVE_PID})" || true

  # Snapshot this server's descendant tree before the parent can exit and
  # reparent EngineCore to pid 1.  Every name match below is limited to this
  # snapshot; never use a box-wide vLLM/python process match here.
  if same_process "${SERVE_PID}" "${SERVE_STARTTIME}"; then frontier="${SERVE_PID}"; fi
  for ((i = 0; i < 32 && ${#frontier} > 0; i++)); do
    next_frontier=""
    for pid_dir in /proc/[0-9]*; do
      pid="${pid_dir##*/}"
      ppid="$(awk '/^PPid:/ { print $2; exit }' "${pid_dir}/status" 2>/dev/null || true)"
      case " ${frontier} " in
        *" ${ppid} "*)
          case " ${descendants} " in
            *" ${pid} "*) ;;
            *) descendants="${descendants} ${pid}"; next_frontier="${next_frontier} ${pid}" ;;
          esac
          ;;
      esac
    done
    frontier="${next_frontier}"
  done

  for pid in ${descendants}; do
    comm="$(cat "/proc/${pid}/comm" 2>/dev/null || true)"
    cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
    case "${comm} ${cmdline}" in
      *keep_gpu*) ;;
      *VLLM::EngineCor*)
        start="$(awk '{ print $22; exit }' "/proc/${pid}/stat" 2>/dev/null || true)"
        [[ -n "${start}" ]] && engine_records="${engine_records} ${pid}:${start}"
        ;;
    esac
  done

  if same_process "${SERVE_PID}" "${SERVE_STARTTIME}"; then kill -TERM "${SERVE_PID}" 2>/dev/null || true; fi
  for record in ${engine_records}; do
    pid="${record%%:*}"; expected_start="${record#*:}"
    if same_process "${pid}" "${expected_start}"; then kill -TERM "${pid}" 2>/dev/null || true; fi
  done

  for ((i = 0; i < 30; i++)); do
    if ! same_process "${SERVE_PID}" "${SERVE_STARTTIME}"; then break; fi
    sleep 0.1 2>/dev/null || true
  done
  if same_process "${SERVE_PID}" "${SERVE_STARTTIME}"; then
    kill -KILL "${SERVE_PID}" 2>/dev/null || true
  fi
  for record in ${engine_records}; do
    pid="${record%%:*}"; expected_start="${record#*:}"
    if same_process "${pid}" "${expected_start}"; then kill -KILL "${pid}" 2>/dev/null || true; fi
  done

  # Give socket teardown a bounded moment, then map any remaining LISTEN
  # inode back to its owning pid for a loud, actionable warning.
  for ((i = 0; i < 30; i++)); do
    port_hex=""
    printf -v port_hex '%04X' "${PORT}" 2>/dev/null || true
    inodes="$(awk -v p=":${port_hex}" '$4 == "0A" && index($2, p) == length($2) - length(p) + 1 { print $10 }' /proc/net/tcp /proc/net/tcp6 2>/dev/null || true)"
    [[ -z "${inodes}" ]] && break
    sleep 0.1 2>/dev/null || true
  done
  if [[ -n "${inodes}" ]]; then
    for pid_dir in /proc/[0-9]*; do
      pid="${pid_dir##*/}"
      for fd in "${pid_dir}"/fd/*; do
        fd_target="$(readlink "${fd}" 2>/dev/null || true)"
        case "${fd_target}" in
          socket:\[*\])
            inode="${fd_target#socket:[}"; inode="${inode%]}"
            case " ${inodes} " in *" ${inode} "*) listener_pids="${listener_pids} ${pid}" ;; esac
            ;;
        esac
      done
    done
    [[ -n "${listener_pids}" ]] || listener_pids=" unknown"
    echo "[serve] WARNING: port ${PORT} is STILL LISTENING after cleanup (offending pid(s):${listener_pids})" >&2 || true
  fi
  return 0
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# 2) Wait until the server is ready
# ---------------------------------------------------------------------------
echo "[serve] waiting for readiness ..."
for i in $(seq 1 180); do
  if curl -sf --noproxy '*' "${API_BASE}/models" >/dev/null 2>&1; then
    echo "[serve] ready after ${i}0s"
    break
  fi
  if ! kill -0 "${SERVE_PID}" 2>/dev/null; then
    echo "[serve] vLLM died during startup; tail of log:"; tail -40 "${SERVE_LOG}"; exit 1
  fi
  sleep 10
done
curl -sf --noproxy '*' "${API_BASE}/models" >/dev/null 2>&1 || { echo "[serve] not ready after 30min"; exit 1; }

# ---------------------------------------------------------------------------
# 3) Write a VLMEvalKit API-model config (class GPT4V -> hits the local server)
# ---------------------------------------------------------------------------
CONFIG_FILE="${WORK_DIR}/configs/${MODEL_NAME}_api.json"
python - "${CONFIG_FILE}" "${MODEL_NAME}" "${SERVED_NAME}" "${API_BASE}" \
  "${MAX_NEW_TOKENS}" "${TEMPERATURE}" "${RETRY}" "${REQUEST_TIMEOUT}" \
  "${TOP_P}" "${TOP_K}" "${PRESENCE_PENALTY}" "${REPETITION_PENALTY}" \
  "${MIN_PIXELS:-}" "${MAX_PIXELS:-}" <<'PY'
import json, os, sys
(cfg, name, served, api_base, max_new, temp, retry, timeout,
 top_p, top_k, presence, repetition, min_px, max_px) = sys.argv[1:15]
model_cfg = {
    # aligned with offline Qwen3VLChat(use_vllm=True): lossless PNG image
    # encoding instead of GPT4V's default lossy JPEG (see qwen3vl_server.py)
    "class": "Qwen3VLServerAPI",
    "model": served,
    "api_base": f"{api_base}/chat/completions",
    "key": "EMPTY",
    "temperature": float(temp),
    "max_tokens": int(max_new),
    "img_detail": "high",
    "retry": int(retry),
    "timeout": int(timeout),
    # every sampling param must be passed explicitly: anything omitted falls
    # back to the model's generation_config.json on the server side, which
    # notably has NO presence_penalty (defaults to 0). presence_penalty=1.5
    # changes greedy decoding too (it edits logits before argmax), and its
    # absence caused a -3.2pp gap on MathVista_MINI via runaway repetition.
    "top_p": float(top_p),
    "top_k": int(top_k),
    "presence_penalty": float(presence),
    "repetition_penalty": float(repetition),
}
# optional parity knob with the offline script's MIN_PIXELS/MAX_PIXELS: sent
# as a top-level `mm_processor_kwargs` field in the chat completion request
# (vLLM forwards it to the HF image processor). Verified empirically to have
# no measurable effect on typical photo-sized benchmarks (min_pixels is a
# floor that real images rarely hit) -- kept for parity / small-image cases.
mm_kwargs = {}
if min_px:
    mm_kwargs["min_pixels"] = int(min_px)
if max_px:
    mm_kwargs["max_pixels"] = int(max_px)
if mm_kwargs:
    model_cfg["mm_processor_kwargs"] = mm_kwargs
# Thinking switch, same semantics as ENABLE_THINKING in the native eval path
# (scripts/native_infer_only.sh) so one knob name means one thing everywhere. Sent as a top-level
# `chat_template_kwargs` in the chat-completion request; vLLM forwards it to apply_chat_template.
# Matters only for models whose template branches on it: Qwen3.5 OPENS a <think> block unless this
# is false, so a base Qwen3.5 baseline evaluated without it answers in thousands of characters of
# chain-of-thought and is not comparable to a checkpoint trained to answer directly.
# Qwen3-VL ignores it (its template emits a bare assistant turn either way).
if os.environ.get("ENABLE_THINKING", "").lower() in ("true", "false"):
    model_cfg["chat_template_kwargs"] = {
        "enable_thinking": os.environ["ENABLE_THINKING"].lower() == "true"}
payload = {"model": {name: model_cfg}}
# Video datasets need constructor kwargs (nframe/fps) that run.py only accepts via the
# config's "data" section (build_dataset_from_config), not the CLI. DATA_CFG_JSON, when
# set, is a JSON dict of {dataset_name: {class, dataset, nframe|fps, ...}}. Empty => the
# config is byte-identical to before (image benchmarks unaffected).
data_cfg = os.environ.get("DATA_CFG_JSON", "")
if data_cfg:
    payload["data"] = json.loads(data_cfg)
with open(cfg, "w") as f:
    json.dump(payload, f, indent=2)
print(f"[config] wrote {cfg}")
PY

# ---------------------------------------------------------------------------
# 4) Run inference through the concurrent API path
# ---------------------------------------------------------------------------
export OPENAI_API_KEY="EMPTY"
read -r -a DATASET_ARGS <<< "${DATASETS//,/ }"
echo "[infer] datasets=${DATASETS}  api_nproc=${API_NPROC}"
# ⚠️ run.py 客户端图像预处理对 transformers 版本极敏感:qwen35(tf 5.5)会把 HallusionBench
# 等 benchmark 压低 ~20pp,与历史数不可比。EVAL 必须走原始栈 /usr/bin/python + .syspkg_shim
# (tf 4.57),仅 vllm serve 用 qwen35。验证 2026-07-23(FC4 step10: 原始栈53.61 vs qwen35 32.88)。
PYEXE="${VLMEVAL_PYEXE:-/usr/bin/python}"
PYTHONPATH="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/Vision-OPD/.syspkg_shim:/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit:${PYTHONPATH:-}" "$PYEXE" -u run.py \
  --config "${CONFIG_FILE}" \
  --data "${DATASET_ARGS[@]}" \
  --work-dir "${WORK_DIR}" \
  --mode infer \
  --api-nproc "${API_NPROC}" \
  --retry "${RETRY}" \
  ${EXTRA_RUN_ARGS:-} \
  --reuse --reuse-aux all

if [[ "$AUTO_RECOVER_FAILED" == 1 ]]; then
  (( RECOVERY_API_NPROC > API_NPROC )) && RECOVERY_API_NPROC="$API_NPROC"
  failed_count=$(python3 - "$WORK_DIR" "$MODEL_NAME" <<'PY'
import pickle
import sys
import zipfile
from pathlib import Path

root, model = Path(sys.argv[1]), sys.argv[2]
failed = 0
run_dirs = list((root / model).glob("T*"))
latest = max(run_dirs, key=lambda path: path.stat().st_mtime) if run_dirs else None
for path in latest.glob(f"{model}_*_checkpoint.pkl") if latest else ():
    with path.open("rb") as f:
        rows = pickle.load(f)
    count = sum("Failed to obtain answer" in str(value) for value in rows.values())
    failed += count
    if count:
        print(f"[recover] {path}: found {count} failed rows", file=sys.stderr)
for path in latest.glob(f"{model}_*.xlsx") if latest else ():
    with zipfile.ZipFile(path) as book:
        count = sum(
            book.read(name).count(b"Failed to obtain answer")
            for name in book.namelist() if name.endswith(".xml")
        )
    failed += count
    if count:
        print(f"[recover] {path}: found {count} failed rows", file=sys.stderr)
print(failed)
PY
  )
  if (( failed_count > 0 )); then
    RECOVERY_CONFIG_FILE="${CONFIG_FILE%.json}_recovery.json"
    python3 - "$CONFIG_FILE" "$RECOVERY_CONFIG_FILE" "$RECOVERY_REQUEST_TIMEOUT" <<'PY'
import json
import sys

source, target, timeout = sys.argv[1:]
with open(source) as f:
    cfg = json.load(f)
for model_cfg in cfg["model"].values():
    model_cfg["timeout"] = int(timeout)
    model_cfg["retry"] = 1
with open(target, "w") as f:
    json.dump(cfg, f, indent=2)
PY
    echo "[recover] rows=${failed_count} api_nproc=${RECOVERY_API_NPROC} timeout=${RECOVERY_REQUEST_TIMEOUT}s"
    PYTHONPATH="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/Vision-OPD/.syspkg_shim:/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit:${PYTHONPATH:-}" "$PYEXE" -u run.py \
      --config "$RECOVERY_CONFIG_FILE" \
      --data "${DATASET_ARGS[@]}" \
      --work-dir "$WORK_DIR" \
      --mode infer \
      --api-nproc "$RECOVERY_API_NPROC" \
      --retry 1 \
      ${EXTRA_RUN_ARGS:-} \
      --reuse --reuse-aux all
  fi
fi

echo "[infer] predictions under ${WORK_DIR}"

# ---------------------------------------------------------------------------
# 5) Normal scoring (same judge path as the offline pipeline)
# ---------------------------------------------------------------------------
if [[ "${SCORE}" != "1" ]]; then
  echo "[score] SCORE=0, skipping judge. Predictions are ready under ${WORK_DIR}."
  exit 0
fi

# restore the proxy (see the note above step 1): the judge API is real
# internet, not localhost, and needs it. Also requires socksio installed
# (`pip install httpx[socks]`) if ALL_PROXY is a socks5h:// URL, otherwise
# judge calls fail silently and MCQ datasets fall back to exact-matching.
[[ -n "${_SAVED_HTTP_PROXY}" ]] && export http_proxy="${_SAVED_HTTP_PROXY}" HTTP_PROXY="${_SAVED_HTTP_PROXY}"
[[ -n "${_SAVED_HTTPS_PROXY}" ]] && export https_proxy="${_SAVED_HTTPS_PROXY}" HTTPS_PROXY="${_SAVED_HTTPS_PROXY}"
[[ -n "${_SAVED_ALL_PROXY}" ]] && export all_proxy="${_SAVED_ALL_PROXY}" ALL_PROXY="${_SAVED_ALL_PROXY}"
unset no_proxy NO_PROXY

# Step 4 exported OPENAI_API_KEY=EMPTY for the local vLLM inference client,
# and that placeholder is still in the environment here. Some datasets'
# evaluate_heuristic (e.g. MathVista_MINI) hardcode a real OpenAIWrapper
# judge regardless of JUDGE/JUDGE_PROVIDER, and fail `model.working()` with
# the placeholder key. Restore the real key from KEY_CONF before scoring.
if [[ -f "${KEY_CONF}" ]]; then
  _REAL_OPENAI_API_KEY="$(grep -m1 '^OPENAI_API_KEY=' "${KEY_CONF}" | cut -d= -f2-)"
  [[ -n "${_REAL_OPENAI_API_KEY}" ]] && export OPENAI_API_KEY="${_REAL_OPENAI_API_KEY}"
fi

mkdir -p "${WORK_DIR}/normal_scoring"
latest_prediction() {
  local ds="$1"
  local model_dir="${WORK_DIR}/${MODEL_NAME}"
  local latest=""
  latest="$(find "${model_dir}" -path "*/T*/*_${ds}.xlsx" -name "${MODEL_NAME}_${ds}.xlsx" 2>/dev/null | sort | tail -1 || true)"
  if [[ -z "${latest}" && -f "${model_dir}/${MODEL_NAME}_${ds}.xlsx" ]]; then
    latest="${model_dir}/${MODEL_NAME}_${ds}.xlsx"
  fi
  [[ -z "${latest}" ]] && { echo "Missing prediction for ${ds} under ${model_dir}" >&2; return 1; }
  echo "${latest}"
}

for ds in "${DATASET_ARGS[@]}"; do
  src="$(latest_prediction "${ds}")" || { echo "[score] skip ${ds} (no prediction)"; continue; }
  pred="${WORK_DIR}/normal_scoring/${MODEL_NAME}_${ds}_normal.xlsx"
  log="${WORK_DIR}/normal_scoring/${MODEL_NAME}_${ds}_normal_${JUDGE}.log"
  cp -f "${src}" "${pred}"
  echo "[score] ${ds}: ${pred}"
  NORMAL_CMD=(
    env PYTHONPATH="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/Vision-OPD/.syspkg_shim:/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit:${PYTHONPATH:-}"
    "${VLMEVAL_PYEXE:-/usr/bin/python}" -u tools/run_normal_eval.py
    --dataset "${ds}"
    --prediction-file "${pred}"
    --judge "${JUDGE}"
    --provider "${JUDGE_PROVIDER}"
    --nproc "${JUDGE_API_NPROC}"
    --retry "${JUDGE_RETRY}"
    --timeout "${JUDGE_TIMEOUT}"
    --temperature "${JUDGE_TEMPERATURE}"
    --key-conf "${KEY_CONF}"
  )
  [[ -n "${JUDGE_MAX_TOKENS}" ]] && NORMAL_CMD+=(--max-tokens "${JUDGE_MAX_TOKENS}")
  "${NORMAL_CMD[@]}" > "${log}" 2>&1 || echo "[score] judge failed for ${ds}, see ${log}"
  perl -0pi -e 's/API Key: [A-Za-z0-9_\-]+/API Key: [REDACTED]/g; s/sk-[A-Za-z0-9_\-]+/[REDACTED]/g' "${log}" 2>/dev/null || true
  grep 'RESULT_JSON=' "${log}" || true
done

echo "[done] normal scoring outputs under ${WORK_DIR}/normal_scoring"
