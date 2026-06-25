#!/usr/bin/env python3
"""Count final judge failures in curated normal VLMEvalKit eval artifacts.

This reports samples that were not successfully judged after retries, not every
transient "GPT API failed to answer" warning printed during retry loops.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BY_MODEL = REPO_ROOT / "outputs_vllm_curated" / "by_model"
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini-2026-03-17"

BENCHMARKS = [
    "MMBench_DEV_EN",
    "MathVista_MINI",
    "CV-Bench-2D",
    "CV-Bench-3D",
    "VStarBench",
    "LogicVista",
    "MMStar",
    "BLINK",
    "DynaMath",
    "WeMath",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def is_smoke_artifact(path: Path) -> bool:
    text = str(path).lower()
    return "first10" in text or "smoke" in text


def parse_prediction_name(path: Path, model_name: str) -> str | None:
    name = path.name
    if not name.startswith(f"{model_name}_") or path.suffix.lower() != ".xlsx":
        return None
    if is_smoke_artifact(path):
        return None
    rest = name[len(model_name) + 1 : -len(path.suffix)]
    for benchmark in sorted(BENCHMARKS, key=len, reverse=True):
        if rest == benchmark:
            return benchmark
    return rest or None


def normal_scoring_artifacts(scoring_dir: Path, model_name: str, benchmark: str) -> list[Path]:
    if not scoring_dir.exists():
        return []
    prefix = f"{model_name}_{benchmark}"
    artifacts = []
    for path in scoring_dir.glob(f"{prefix}*"):
        if not path.is_file() or is_smoke_artifact(path):
            continue
        if "llm_only" in path.name:
            continue
        if path.suffix.lower() not in {".xlsx", ".csv", ".pkl"}:
            continue
        if "_gpt-" in path.name or path.name.endswith("_acc.csv") or path.name.endswith("_score.csv"):
            artifacts.append(path)
    return sorted(artifacts)


def count_with_reporter(prediction_file: Path, benchmark: str, judge_model: str) -> dict[str, Any]:
    from vlmeval.smp.status_report import _resolve_dataset_reporter

    reporter = _resolve_dataset_reporter(benchmark)
    infer_report = reporter.report_infer_err(prediction_file)
    infer_total = int(infer_report.get("total") or 0)
    infer_failed = int(infer_report.get("failed") or 0)
    judge_report = reporter.report_judge_err(
        prediction_file,
        total_samples=infer_total,
        judge_model=judge_model,
    )
    return {
        "infer_failed": int(judge_report.get("infer_failed", infer_failed) or infer_failed),
        "infer_total": infer_total,
        "judge_failed": int(judge_report.get("failed") or 0),
        "judge_total": int(judge_report.get("total") or 0),
    }


def collect_rows(by_model: Path, judge_model: str, include_missing_scoring: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not by_model.exists():
        raise FileNotFoundError(f"by_model directory not found: {by_model}")

    for model_dir in sorted(p for p in by_model.iterdir() if p.is_dir()):
        model_name = model_dir.name
        results_dir = model_dir / "results"
        scoring_dir = model_dir / "scoring"
        if not results_dir.exists():
            continue
        for prediction_file in sorted(results_dir.glob(f"{model_name}_*.xlsx")):
            benchmark = parse_prediction_name(prediction_file, model_name)
            if not benchmark:
                continue
            artifacts = normal_scoring_artifacts(scoring_dir, model_name, benchmark)
            if not artifacts and not include_missing_scoring:
                continue
            try:
                counts = count_with_reporter(prediction_file, benchmark, judge_model)
                error = ""
            except Exception as exc:  # Keep scanning other artifacts.
                counts = {
                    "infer_failed": None,
                    "infer_total": None,
                    "judge_failed": None,
                    "judge_total": None,
                }
                error = f"{type(exc).__name__}: {exc}"
            judge_total = counts["judge_total"] or 0
            judge_failed = counts["judge_failed"] or 0
            rows.append(
                {
                    "model": model_name,
                    "benchmark": benchmark,
                    "judge_failed": judge_failed,
                    "judge_total": judge_total,
                    "judge_fail_rate": (judge_failed / judge_total) if judge_total else None,
                    "infer_failed": counts["infer_failed"],
                    "infer_total": counts["infer_total"],
                    "scoring_artifacts": len(artifacts),
                    "prediction_file": rel(prediction_file),
                    "error": error,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "benchmark",
        "judge_failed",
        "judge_total",
        "judge_fail_rate",
        "infer_failed",
        "infer_total",
        "scoring_artifacts",
        "prediction_file",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_markdown(rows: list[dict[str, Any]], *, only_failures: bool) -> None:
    display_rows = [r for r in rows if not only_failures or r["judge_failed"]]
    total_failed = sum(int(r["judge_failed"] or 0) for r in rows)
    total_judged = sum(int(r["judge_total"] or 0) for r in rows)
    print(f"Total final judge failures: {total_failed}/{total_judged}")
    print()
    print("| Model | Benchmark | Judge failed | Judge total | Judge fail rate | Infer failed |")
    print("|---|---|---:|---:|---:|---:|")
    for row in display_rows:
        rate = row["judge_fail_rate"]
        rate_text = "" if rate is None else f"{rate * 100:.4f}%"
        print(
            "| {model} | {benchmark} | {judge_failed} | {judge_total} | {rate} | {infer_failed} |".format(
                model=row["model"],
                benchmark=row["benchmark"],
                judge_failed=row["judge_failed"],
                judge_total=row["judge_total"],
                rate=rate_text,
                infer_failed=row["infer_failed"],
            )
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-model", type=Path, default=DEFAULT_BY_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--include-missing-scoring", action="store_true")
    parser.add_argument("--only-failures", action="store_true", help="Only print rows with judge_failed > 0.")
    parser.add_argument("--csv", type=Path, help="Optional CSV output path.")
    parser.add_argument("--json", type=Path, help="Optional JSON output path.")
    args = parser.parse_args()

    rows = collect_rows(args.by_model, args.judge_model, args.include_missing_scoring)
    rows.sort(key=lambda r: (-int(r["judge_failed"] or 0), r["model"], r["benchmark"]))

    if args.csv:
        write_csv(args.csv, rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print_markdown(rows, only_failures=args.only_failures)
    if args.csv:
        print(f"\nCSV written: {rel(args.csv)}")
    if args.json:
        print(f"JSON written: {rel(args.json)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
