#!/usr/bin/env python3
"""Re-run HRBench judge on existing prediction files with a working gpt-5.4-mini judge.

Reuses the in-repo HRBenchDataset.evaluate() logic; copies the prediction file to a
fresh work dir so the cached _acc.csv (from the exact-match fallback run) is ignored.
"""
import os
import shutil
import sys

REPO = "/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit"
sys.path.insert(0, REPO)

os.environ.setdefault("KEY_CONF", "/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/config/key.conf")
os.environ.setdefault("LMUData", "/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/cache/simple-mmeval/datasets")
os.environ.setdefault("HF_HOME", "/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLMEVAL_REQUIRE_WORKING_JUDGE", "1")
os.environ.setdefault("API_NPROC", "32")

from vlmeval.dataset import build_dataset
from vlmeval.dataset.utils.judge_util import build_judge

OUT_ROOT = "/mnt/bn/tns-algo-video-vlm-ruby/yijunliang/project/opsd/VLMEvalKit/outputs_vllm_curated/hrbench_rerun_judge_20260625"

JUDGE_KW = dict(
    model="gpt-5.4-mini-2026-03-17",
    provider="tiktok_azure",
    retry=6,
    wait=5,
    timeout=600,
)

# (model_label, prediction_file)
TARGETS = [
    ("vision_opd_qwen3vl4b_global_step65", f"{REPO}/outputs_vllm_curated/by_model/vision_opd_qwen3vl4b_global_step65/results/vision_opd_qwen3vl4b_global_step65_HRBench4K.xlsx"),
    ("vision_opd_qwen3vl4b_global_step65", f"{REPO}/outputs_vllm_curated/by_model/vision_opd_qwen3vl4b_global_step65/results/vision_opd_qwen3vl4b_global_step65_HRBench8K.xlsx"),
    ("Qwen3-VL-4B-Instruct", f"{REPO}/outputs_vllm_curated/by_model/Qwen3-VL-4B-Instruct/results/Qwen3-VL-4B-Instruct_HRBench4K.xlsx"),
    ("Qwen3-VL-4B-Instruct", f"{REPO}/outputs_vllm_curated/by_model/Qwen3-VL-4B-Instruct/results/Qwen3-VL-4B-Instruct_HRBench8K.xlsx"),
]

def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    judge = build_judge(**JUDGE_KW)
    print(f"[judge] working={judge.working()}", flush=True)
    if not judge.working():
        print("[FATAL] judge not working", flush=True)
        sys.exit(1)

    results = {}
    for model_label, pred_file in TARGETS:
        ds_name = os.path.basename(pred_file).split("_HRBench")[-1].rsplit(".xlsx", 1)[0]
        if not ds_name:
            ds_name = "HRBench4K"
        # HRBench dataset names: HRBench4K / HRBench8K
        dataset_name = ds_name if ds_name.startswith("HRBench") else "HRBench4K"
        ds = build_dataset(dataset_name)

        # fresh work copy so old _acc.csv (exact-match) is not reused
        work_dir = os.path.join(OUT_ROOT, model_label)
        os.makedirs(work_dir, exist_ok=True)
        dst = os.path.join(work_dir, os.path.basename(pred_file))
        # remove any stale acc/result intermediates named after dst
        base = dst[: -len(".xlsx")]
        for suffix in ["_acc.csv", "_gpt-5.4-mini-2026-03-17_result.pkl",
                       "_gpt-5.4-mini-2026-03-17_result.xlsx"]:
            p = base + suffix
            if os.path.exists(p):
                os.remove(p)
        shutil.copy2(pred_file, dst)

        print(f"\n=== {model_label} / {dataset_name} ===", flush=True)
        print(f"    pred: {dst}", flush=True)
        jk = dict(JUDGE_KW)
        jk["nproc"] = int(os.environ.get("API_NPROC", "32"))
        acc = ds.evaluate(dst, **jk)
        print(f"    ACC:\n{acc}", flush=True)
        results[f"{model_label}/{dataset_name}"] = acc

    print("\n\n========== SUMMARY ==========")
    for k, v in results.items():
        print(f"\n--- {k} ---")
        print(v)

if __name__ == "__main__":
    main()
