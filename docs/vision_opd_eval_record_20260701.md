# Vision-OPD Qwen3-VL-2B Eval Record (2026-07-01)

This note records the main VLMEvalKit result locations and the currently consolidated scores for the Vision-OPD 2B variants stored on the shared NAS.

## Model Checkpoints

- `Vision-OPD-baseline-Qwen3-VL-2B-Instruct/global_step_65`
- `Vision-OPD-noimg-Qwen3-VL-2B-Instruct/global_step_62`
- `Vision-OPD-black-Qwen3-VL-2B-Instruct/global_step_65`
- `Vision-OPD-degrade-Qwen3-VL-2B-Instruct/global_step_62`
- `Vision-OPD-qvis-Qwen3-VL-2B-Instruct/global_step_62`
- `Vision-OPD-visionopd-Qwen3-VL-2B-Instruct/global_step_65`

## Main Result Directories

### Baseline

- `outputs_vllm_curated/visionopd_qwen3vl2b_step65_temp0_4096_plus_hrbench_0701_qwen3vl2b_temp0_4096_generic_eval`

### Noimg

- `outputs_vllm_curated/visionopd_noimg_qwen3vl2b_step62_temp0_4096_plus_hrbench_0701_qwen3vl2b_temp0_4096_generic_eval`

### Black

- `outputs_vllm_curated/visionopd_2B_blackckp65_qwen3vl2b_temp0_4096_generic_eval`

### Degrade

- `outputs_vllm_curated/visionopd_2B_resckp62_qwen3vl2b_temp0_4096_generic_eval`

### Qvis

- `outputs_vllm_curated/visionopd_2B_qvisckp62_qwen3vl2b_temp0_4096_generic_eval`

### VisionOPD

- Main root:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038`
- Core strict scoring:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630`
- HRBench4K strict rerun/scoring:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_hr4k_strict_rejudge_0701`
- HRBench8K strict scoring:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/hrbench_rejudge_gpt54_wait_0630`
- Raw HR/Zoom inference:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_hr_zoom_eval`
- HRBench4K rerun inference:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_hr4k_rerun_gpu2`

## Consolidated Scores

Note: the `visionopd` row below comes from the strict/rejudge path above. The other rows come from `normal_scoring`.

| model | BLINK | MMStar | MMBench_DEV_EN | VStarBench | MathVista_MINI | HRBench4K | HRBench8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 55.44 | 58.87 | 0.6924 | 72.25 | 61.8 | 0.7325 | 0.6963 |
| noimg | 55.50 | 61.20 | 0.7655 | 73.82 | 63.2 | 0.7575 | 0.7138 |
| black | 54.71 | 60.33 | 0.7646 | 73.82 | 63.6 | 0.7525 | 0.7063 |
| degrade | 54.45 | 61.87 | 0.7509 | 74.35 | 64.9 | 0.7513 | 0.7175 |
| qvis | 53.34 | 61.20 | 0.7543 | 71.20 | 62.7 | 0.7525 | 0.7125 |
| visionopd | 47.55 | 58.60 | 0.7552 | 75.39 | 61.1 | 0.7488 | 0.7038 |

## Source Files Used For VisionOPD Row

- BLINK:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_correct_BLINK_strict_acc.csv`
- MMStar:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_correct_MMStar_strict_acc.csv`
- MMBench_DEV_EN:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_correct_MMBench_DEV_EN_strict_acc.csv`
- VStarBench:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_correct_VStarBench_strict_acc.csv`
- MathVista_MINI:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_core_strict_rejudge_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_correct_MathVista_MINI_strict_gpt-5.4-mini-2026-03-17_score.csv`
- HRBench4K:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/visionopd_hr4k_strict_rejudge_0701/preds/visionopd_qwen3vl2b_step65_temp0_4096_hr_judge_HRBench4K_normal_acc.csv`
- HRBench8K:
  `outputs_vllm_curated/remaining_vlmeval_20260630_2038/hrbench_rejudge_gpt54_wait_0630/preds/visionopd_qwen3vl2b_step65_temp0_4096_hr_judge_HRBench8K_normal_acc.csv`

## Targeted Reruns

The following targeted reruns were launched on 2026-07-01 using the current default eval setting:

- inference: `temperature=0.0`, `max_new_tokens=4096`
- judge: `gpt-5.4-mini-2026-03-17`, provider `tiktok_azure`, `temperature=0.0`
- scoring mode: `normal_scoring`

| target | previous score | rerun score | delta | judge API failures | judge parse failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| `visionopd` / `BLINK` | 47.5539 | 47.5013 | -0.0526 | 0 | 0 |
| `baseline` / `MMBench_DEV_EN` | 0.6924 | 0.6942 | +0.0017 | 0 | 0 |
| `Qwen3-VL-2B-Instruct` / `HRBench4K` | 0.71125 | 0.71125 | 0 | 0 | 0 |

### Rerun Output Directories

- `visionopd` / `BLINK`:
  `outputs_vllm_curated/visionopd_step65_blink_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring`
- `baseline` / `MMBench_DEV_EN`:
  `outputs_vllm_curated/baseline_step65_mmbench_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring`
- `Qwen3-VL-2B-Instruct` / `HRBench4K`:
  `outputs_vllm_curated/qwen3vl2b_instruct_hrbench4k_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring`

### Rerun Score Files

- `visionopd` / `BLINK`:
  `outputs_vllm_curated/visionopd_step65_blink_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring/visionopd_step65_blink_rerun_20260701_BLINK_normal_acc.csv`
- `baseline` / `MMBench_DEV_EN`:
  `outputs_vllm_curated/baseline_step65_mmbench_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring/baseline_step65_mmbench_rerun_20260701_MMBench_DEV_EN_normal_acc.csv`
- `Qwen3-VL-2B-Instruct` / `HRBench4K`:
  `outputs_vllm_curated/qwen3vl2b_instruct_hrbench4k_rerun_20260701_qwen3vl2b_temp0_4096_generic_eval/normal_scoring/qwen3vl2b_instruct_hrbench4k_rerun_20260701_HRBench4K_normal_acc.csv`
