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
TP_SIZE="${TP_SIZE:-1}"                       # 4B -> 1; bump only if OOM
# client-side concurrency (should be >= MAX_NUM_SEQS).
# ⚠️ HRBench8K 是 8K 大图:nproc=256 时客户端侧的图像预处理会成批挂掉,表现为
# "Failed to obtain answer via API" 而 **服务端 serve log 全是 200**(实测 734/800 请求
# 到达服务端、零 4xx/5xx,失败的请求根本没发出去)。稳定 8~10% 失败率,污染过 K100/8B 两行。
# 同一失败模式在 video 线是抽帧超时,处方相同:降并发。DATASETS 只含 HRBench8K 时自动降到 16。
if [[ -z "${API_NPROC:-}" ]] && [[ "${DATASETS:-}" == "HRBench8K" ]]; then
  API_NPROC=16
  echo "[guard] DATASETS=HRBench8K -> API_NPROC defaults to 16 (256 causes ~9% client-side failures)"
fi
API_NPROC="${API_NPROC:-256}"
# API_TIMEOUT (seconds): optional override for the per-request client timeout (default 300 in
# vlmeval/api/gpt.py stays untouched when unset - historical comparability). Needed for ckpts
# whose greedy outputs run long (e.g. reverse-KL 4B, max ~16k chars => >300s per request).
if [[ -n "${API_TIMEOUT:-}" ]]; then
  export VLMEVAL_API_TIMEOUT="${API_TIMEOUT}"
  echo "[guard] API_TIMEOUT=${API_TIMEOUT}s -> exporting VLMEVAL_API_TIMEOUT (client request timeout override)"
fi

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
# 同理 HF_HOME：MME-RealWorld 的 tsv 生成在 HF 缓存 snapshot 内，不是 LMUData。
# 容器无外网，HF_HOME 不指 NAS 就会 snapshot_download 失败并静默 skip 整个数据集。
export HF_HOME="${HF_HOME:-${OPSD_ROOT}/../cache}"
# 且必须 offline：MME-RealWorld 的 tsv 是 generate_tsv() 在本机现拼的，与作者用不同 pandas
# 生成的版本 md5 天然对不上，check_integrity 必失败 → 走 snapshot_download → 容器无网即挂。
# HF_HUB_OFFLINE=1 让 snapshot_download 直接返回本地 snapshot 路径，不联网（实测：代理指向
# 黑洞时 MME-RealWorld-CN 仍能加载 5917 行）。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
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
vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --limit-mm-per-prompt "{\"image\": ${LIMIT_IMG}}" \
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

echo "[infer] predictions under ${WORK_DIR}"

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

# ---------------------------------------------------------------------------
# 4b) 失败率硬闸 —— 本管线过去唯一的判据是 exit code,而带 "Failed to obtain answer
#     via API" 的预测会被原样送去 judge 并算出一个**看起来正常**的分数。K100×Q3.5-4B
#     (8.5%)、ours/union×Q3-VL-8B(9.4/8.8%)三行都是这样静默产出的,事后才靠人工抽查发现。
#     从此:任何 dataset 只要有一条失败,就不给它判分,并在 WORK_DIR 留下 .INFER_FAILED 标记,
#     脚本最后以非零退出。干净的 dataset 不受影响,照常判分(不浪费已经跑对的部分)。
# ---------------------------------------------------------------------------
CONTAMINATED=""
for ds in "${DATASET_ARGS[@]}"; do
  src="$(latest_prediction "${ds}")" || continue
  nfail="$(PYTHONPATH="/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/Vision-OPD/.syspkg_shim:${PYTHONPATH:-}" "${VLMEVAL_PYEXE:-/usr/bin/python}" - "$src" <<'PYCHK'
import sys
try:
    import pandas as pd
    d = pd.read_excel(sys.argv[1]) if sys.argv[1].endswith((".xlsx", ".xls")) else pd.read_pickle(sys.argv[1])
    col = next((c for c in d.columns if str(c).lower() in ("prediction", "res")), None)
    if col is None:
        print("-1"); sys.exit(0)
    s = d[col].astype(str)
    print(f"{int(s.str.contains('Failed to obtain answer via API', na=False).sum())} {len(s)}")
except Exception:
    print("-1")
PYCHK
)"
  set -- ${nfail}
  if [[ "${1:--1}" == "-1" ]]; then
    echo "[guard] ${ds}: 无法校验失败率(读取预测文件失败) — 按污染处理"
    CONTAMINATED="${CONTAMINATED} ${ds}"
  elif (( $1 > 0 )); then
    pct=$(awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", 100*a/b}')
    echo "[guard] ❌ ${ds}: ${1}/${2} (${pct}%) 条 infer 失败 — 跳过判分,该结果不可用"
    echo "${ds} ${1}/${2} ${pct}%" >> "${WORK_DIR}/.INFER_FAILED"
    CONTAMINATED="${CONTAMINATED} ${ds}"
  else
    echo "[guard] ✅ ${ds}: 0/${2} 失败"
  fi
done
if [[ -n "${CONTAMINATED}" ]]; then
  echo "[guard] 受污染 dataset:${CONTAMINATED} — 处方:重跑时降 API_NPROC(HR8K 用 16)"
fi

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

for ds in "${DATASET_ARGS[@]}"; do
  if [[ " ${CONTAMINATED} " == *" ${ds} "* ]]; then
    echo "[score] skip ${ds} — infer 有失败样本(见 ${WORK_DIR}/.INFER_FAILED)"; continue
  fi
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
if [[ -n "${CONTAMINATED:-}" ]]; then
  echo "[guard] 以非零退出:${CONTAMINATED} 的推理有失败样本,其分数未产出"
  exit 3
fi
