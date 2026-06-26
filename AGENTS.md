# Repository Working Notes

## Baseline / Trained vLLM Evaluation

Use vLLM for both baseline and trained-model evaluation runs unless explicitly asked to use a different inference backend.

- For Qwen3-VL-2B baseline and trained-model runs, use the canonical dynamic
  VLMEvalKit setting unless the user explicitly asks for fixed-token or another
  generation setup:

```bash
GPU_IDS=2 \
MODEL_NAME=qwen3vl2b_my_model_vlmeval_dynamic_temp0_8192 \
MODEL_PATH=/path/to/model-or-merged-adapter \
DATASETS=BLINK,MMStar,MMBench_DEV_EN,VStarBench,MathVista_MINI \
MODE=all \
BACKGROUND=1 \
bash shell_scripts/eval_qwen3vl2b_dynamic_temp0_8192.sh
```

This script fixes the current comparison setting:
`temperature=0.0`, `max_new_tokens=8192`, `use_custom_prompt=false`,
`use_vllm=true`, `min_pixels=1003520`, `max_pixels=12845056`, `top_p=0.8`,
`top_k=20`, and `presence_penalty=1.5`. Use `MODE=infer` for inference only
and `MODE=eval` for scoring existing prediction files with normal VLMEvalKit
matching plus GPT judge where needed.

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
--judge-api-nproc 32 \
--judge-retry 6 \
--judge-timeout 600
```

The helper scripts above already pass these judge settings when `USE_TIKTOK_JUDGE=1`.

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
```

- Treat `tools/render_experiment_report.py` as the source of truth for regenerating the Markdown and JSON summary; do not edit the Markdown report by hand.
- The report should include VLLM accuracies, `running` / `missing` status, and normal-vs-LLM-only disagreement counts.
- For `qwen3vl4b_trained_ckpt152` on `MMBench_DEV_EN`, prefer the completed raw rerun JSONL under `outputs_vllm_curated/analysis/qwen3vl4b_trained_ckpt152_mmbdev_llm_judge_raw_rerun/` over the old cached LLM-only result when computing disagreement counts.
