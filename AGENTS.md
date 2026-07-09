# Repository Working Notes

## Baseline / Trained vLLM Evaluation

Use vLLM for both baseline and trained-model evaluation runs unless explicitly asked to use a different inference backend.

All new Qwen3-VL-2B evaluation comparisons should use the default
`qwen3vl2b_temp0_4096_generic` setting below unless the user explicitly requests
an `8192` output length, a fixed-token/mechanism ablation, or a different
generation setup. Do not mix these results with older `dynamic-default`,
`temperature=0.7`, or `max_new_tokens=8192` runs in the same comparison table.

- For Qwen3-VL-2B baseline and trained-model runs that need merge, inference,
  and fresh normal scoring in one command, prefer:

```bash
GPU_IDS=2 \
MODEL_NAME=qwen3vl2b_my_model_temp0_4096 \
MODEL_PATH=/path/to/model-or-merged-adapter \
BACKGROUND=1 \
bash shell_scripts/eval_model_temp0_4096.sh
```

For an unmerged LoRA checkpoint, pass `CKPT_PATH` instead of `MODEL_PATH`; the
script merges it to `${CKPT_PATH}-merged` via `${UNSUP_ROOT}/eval/merge.py` if
needed:

```bash
GPU_IDS=2 \
MODEL_NAME=qwen3vl2b_my_model_temp0_4096 \
CKPT_PATH=/path/to/checkpoint-300 \
BACKGROUND=1 \
bash shell_scripts/eval_model_temp0_4096.sh
```

This script runs `run.py --mode infer`, then copies each prediction workbook to
`${WORK_DIR}/normal_scoring/` and recomputes normal scoring from fresh auxiliary
files. That path preserves benchmark direct extraction / matching / prefetch and
uses LLM judge only as normal fallback. It clears `VLMEVAL_MCQ_LLM_ONLY` and
`VLMEVAL_MATHVISTA_LLM_ONLY` through `tools/run_normal_eval.py`. Keep
`MAX_NEW_TOKENS=4096`, `TEMPERATURE=0.0`, `JUDGE_TEMPERATURE=0.0`, and
`KEY_CONF=${OPSD_ROOT}/config/key.conf` unless the user explicitly requests a
different setup. `JUDGE_MAX_TOKENS` is empty by default in
`eval_model_temp0_4096.sh`, so MathVista / MathVerse / MathVision-style
evaluators can use their dataset-internal judge token limits without duplicate
`max_tokens` errors.

- For Qwen3-VL-2B baseline and trained-model runs where the older single
  VLMEvalKit `run.py --mode all/eval` flow is sufficient, use the older
  dynamic 8192 script only when the user explicitly asks for that setting:

```bash
GPU_IDS=2 \
MODEL_NAME=qwen3vl2b_my_model_vlmeval_dynamic_temp0_8192 \
MODEL_PATH=/path/to/model-or-merged-adapter \
DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI \
MODE=all \
BACKGROUND=1 \
bash shell_scripts/eval_qwen3vl2b_dynamic_temp0_8192.sh
```

That older script fixes:
`temperature=0.0`, `max_new_tokens=8192`, `use_custom_prompt=false`,
`use_vllm=true`, `top_p=0.8`, `top_k=20`, and `presence_penalty=1.5`.
Do not set `min_pixels` or `max_pixels` for that dynamic setting;
it should match the VLMEvalKit built-in Qwen3-VL-2B visual resize behavior,
with only deterministic generation and output length changed. Use `MODE=infer`
for inference only and `MODE=eval` for scoring existing prediction files with
normal VLMEvalKit matching plus GPT judge where needed.

For MathVista / MathVista_MINI scoring, use the upstream VLMEvalKit default
answer-extraction prompt in `vlmeval/dataset/utils/mathvista.py`. The LLM judge
is used only as answer extraction after direct prefetch fails, with the default
five in-context examples. Keep MathVista judge calls at `temperature=0` for
repeatability.

When rerunning MathVista scoring to check reproducibility or after changing the
judge prompt, reuse the inference predictions but do not reuse old judge
auxiliary files:

```bash
GPU_IDS=0 \
DATASETS=MathVista_MINI \
MODEL_NAME=qwen3vl2b_base_mathvista_temp0_8192 \
MODE=eval \
REUSE=1 \
REUSE_AUX=infer \
BACKGROUND=1 \
bash shell_scripts/eval_qwen3vl2b_dynamic_temp0_8192.sh
```

This avoids rerunning vLLM inference while forcing a fresh MathVista extraction
pass under the current prompt. `REUSE_AUX=all` may reuse stale `*_gpt-*.pkl` or
`*_gpt-*.xlsx` judge outputs and should not be used when validating judge prompt
changes.

Canonical scoring is **normal VLMEvalKit matching/scoring plus GPT judge
fallback only when the benchmark evaluator cannot decide by direct extraction,
prefetch, exact/rule matching, or the benchmark's normal deterministic scorer**.
This is not LLM-only judging. Do not use `tools/run_llm_only_eval.py` or
`*_llm_only*` outputs for the main result unless the user explicitly requests an
LLM-only audit.

Current default setting: `qwen3vl2b_temp0_4096_generic`. It matches the
completed base / dyn-res / dyn-qvis / dyn-noimg reference runs:
`temperature=0.0`, `max_new_tokens=4096`, `use_custom_prompt=false`,
`use_vllm=true`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.0`,
`presence_penalty=1.5`, and normal VLMEvalKit scoring with TikTok Azure judge
fallback at `temperature=0.0`. Use:

```bash
GPU_IDS=0 \
MODEL_NAME=qwen3vl2b_base_math_more_temp0_4096 \
DATASETS=MMMU_DEV_VAL,MathVerse_MINI,WeMath,MathVision \
BACKGROUND=1 \
bash shell_scripts/eval_model_temp0_4096.sh
```

Override `DATASETS=...` for additional benchmarks. Set
`JUDGE_MAX_TOKENS=2048` only for benchmarks where an explicit judge token cap is
required and known not to conflict.

### Optional: `BACKEND=vllm_server` (high-throughput / high-SM-utilization mode)

`eval_model_temp0_4096.sh` supports `BACKEND=vllm_server` as a drop-in
alternative to the default `BACKEND=offline` path. It serves the model with
vLLM's OpenAI-compatible endpoint (`vllm serve`) and drives inference through
concurrent HTTP requests (via `Qwen3VLServerAPI`, a `GPT4V` subclass with
lossless PNG image encoding instead of the default lossy JPEG) instead of the
serial offline `LLM.generate()` loop. This raises GPU SM utilization and
throughput roughly 4-5x on prefill-light, high-concurrency workloads, at the
cost of requiring a merged `MODEL_PATH` (no LoRA auto-merge in this mode).

```bash
BACKEND=vllm_server \
GPU_IDS=0 \
MODEL_NAME=qwen3vl2b_my_model_temp0_4096_server \
MODEL_PATH=/path/to/merged-model \
DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI,HRBench4K,HRBench8K \
bash shell_scripts/eval_model_temp0_4096.sh
```

It reuses the same `MAX_NEW_TOKENS`/`TEMPERATURE`/`TOP_P`/`TOP_K`/
`PRESENCE_PENALTY`/`REPETITION_PENALTY`/`JUDGE*`/`KEY_CONF` env vars as the
offline path with identical defaults, and its normal-scoring stage calls the
same `tools/run_normal_eval.py` path. **All sampling params must be passed
explicitly to the request** -- anything omitted falls back to the served
model's own `generation_config.json`, which has no `presence_penalty` field
(defaults to 0); a missing `presence_penalty=1.5` alone caused a measured
-3.2pp gap on MathVista_MINI via runaway repetition before this was fixed.

Validated on Qwen3-VL-2B-Instruct across all 7 benchmarks above (temp0/4096,
full datasets, GPT judge scoring): sample-weighted accuracy vs. the offline
path differs by **+0.4pp** overall, with every individual benchmark within
±1.5pp. Per-sample raw-text agreement between the two paths is only ~85-90%
even under matched settings (confirmed batching/concurrency is not the cause:
forcing `max-num-seqs=1` on the server did not change the agreement rate) --
attributed to differing image-resize implementations (client-side PIL bicubic
via `qwen_vl_utils` offline vs. the server-side HF `Qwen2VLImageProcessorFast`
resize) plus inherent GPU floating-point non-associativity, both below the
threshold worth chasing further. Aggregate benchmark scores are unaffected
because per-sample flips are concentrated in a model's already-uncertain
near-random-chance samples (e.g. BLINK's correspondence/Jigsaw subtasks) and
roughly cancel out; use the offline path for final reported numbers if
bit-for-bit reproducibility with historical results matters, use
`BACKEND=vllm_server` for fast iteration (checkpoint screening, sweeps).

Known caveats: (1) `MathVista_MINI` scoring needs a real network path to the
judge API -- if the shell environment sets `http_proxy`/`https_proxy`, do not
unset them for the judge step (the script only unsets them for the local
vLLM server calls); (2) if `socksio` is not installed, judge calls routed
through an `ALL_PROXY=socks5h://...` proxy fail silently and VLMEvalKit's MCQ
evaluator falls back to pure rule-based exact-matching without erroring --
install `httpx[socks]` and re-score if judge-scored accuracy looks
unexpectedly low with no visible errors in the logs.

For one-off fresh normal scoring on existing predictions, use
`tools/run_normal_eval.py` on a copied prediction file so stale `*_gpt-*.pkl`,
`*_gpt-*.xlsx`, `*_acc.csv`, or `*_score.csv` files cannot be reused. Set
`--temperature 0.0`, `--provider tiktok_azure`, and `--key-conf
${OPSD_ROOT}/config/key.conf` for Azure judge calls.

- For baseline Qwen3-VL-4B-Instruct runs, prefer:

```bash
CUDA_VISIBLE_DEVICES=0 USE_TIKTOK_JUDGE=1 MODE=all shell_scripts/eval_qwen3vl_4b_instruct_vllm_gpu1.sh
```

- For trained Qwen3-VL-4B checkpoints, prefer:

```bash
GPU_IDS=0,1 CKPT_MODE=latest USE_TIKTOK_JUDGE=1 shell_scripts/eval_qwen3vl4b_trained_ckpts.sh
```

- Use `DRY_RUN=1` with either script to inspect merge, inference, and judging commands before launching long jobs.
- Keep `KEY_CONF` pointed at `${OPSD_ROOT}/config/key.conf` unless a different credential file is explicitly requested.
- Use normal VLMEvalKit matching/scoring by default. In practice this means running the normal `run.py --mode all` or `run.py --mode eval` path with direct extraction/prefetch enabled where supported, and Azure API judging only when the benchmark's normal evaluator needs GPT-style matching.
- Do not run LLM-only judging (`tools/run_llm_only_eval.py` or `*_llm_only*` outputs) unless explicitly requested.
- When normal matching needs an API judge, use the TikTok Azure provider:

```bash
--judge gpt-5.4-mini-2026-03-17 \
--judge-args '{"provider":"tiktok_azure"}' \
--judge-api-nproc 8 \
--judge-retry 6 \
--judge-timeout 600
```

The canonical 2B script above already passes these judge settings in `MODE=all`
and `MODE=eval`. Keep `KEY_CONF` pointed at
`${OPSD_ROOT}/config/key.conf`; on this machine that is
`/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/config/key.conf`.

## Evaluation Result Organization

Keep generated vLLM evaluation artifacts organized under the flat by-model layout:

```text
outputs_vllm_curated/by_model/$MODEL_NAME/results
outputs_vllm_curated/by_model/$MODEL_NAME/scoring
```

- Put raw model inference outputs in `results/`, for example `*_BLINK.xlsx`, `*_MMBench_DEV_EN.xlsx`, `*_MMStar.xlsx`, and other benchmark prediction workbooks.
- Put normal scoring outputs in `scoring/`, including `*_acc.csv`, `*_score.csv`, `*_gpt-*_result.xlsx`, and `*_gpt-*_result.pkl`.
- Put LLM-only judging outputs in `scoring/`, including all `*_llm_only*` files.
- Leave configs, logs, status files, manifests, and analysis artifacts in their existing locations unless explicitly asked to reorganize them.
- Do not move or rewrite files being written by active evaluation or judge processes.
- Use `outputs_vllm_curated/<run_name>` for temporary evaluation work directories; do not default new evaluation scripts to `outputs/`.
- Keep architecture/checkpoint identity in the model directory name itself. Do not add an extra architecture directory level under `by_model`.
- Normalize known legacy aliases into the canonical model directory when organizing results, e.g. `qwen3vl4b_normal_vllm_ckpt606` belongs under `qwen3vl4b_trained_ckpt152like_4gpu_ckpt606`, and `qwen3vl4b_qgen_vllm_ckpt500` belongs under `qwen3vl4b_qgen_mix_virl39k_ckpt500`.

After new vLLM results are generated or copied into `outputs_vllm_curated`, run:

```bash
python tools/organize_curated_by_model.py
python tools/render_experiment_report.py
```

The organizer is intended to be idempotent: it moves result artifacts into the by-model structure and removes identical duplicate result files.
Only run it after confirming no active evaluation or judge process is writing files in the source work directory.

Maintain the human-facing result report at:

```text
outputs_vllm_curated/experiment_results.md
outputs_vllm_curated/experiment_results_summary.json
outputs_vllm_curated/evaluation_process_status.md
```

- Treat `tools/render_experiment_report.py` as the source of truth for regenerating the Markdown and JSON summary; do not edit the Markdown report by hand.
- The report should include VLLM accuracies, `running` / `missing` status, and normal-vs-LLM-only disagreement counts.
- For `qwen3vl4b_trained_ckpt152` on `MMBench_DEV_EN`, prefer the completed raw rerun JSONL under `outputs_vllm_curated/analysis/qwen3vl4b_trained_ckpt152_mmbdev_llm_judge_raw_rerun/` over the old cached LLM-only result when computing disagreement counts.

Maintain the process-status table at `outputs_vllm_curated/evaluation_process_status.md`.

- Whenever creating, queuing, restarting, stopping, completing, or discovering failure for any evaluation or inference job, update `evaluation_process_status.md` in the same turn.
- The status table should state, per experiment/model, whether it is running inference, running evaluation/scoring, queued/waiting for a GPU, completed/idle, failed, or missing work.
- Include the relevant tmux session name, GPU assignment, work directory, current dataset, and a short note for failures when available.
- If no evaluation or inference process is active, explicitly record that running inference and running evaluation/scoring are both `none`.
- After refreshing the process-status table, regenerate `experiment_results.md` and `experiment_results_summary.json` when result files or running/missing statuses changed.
