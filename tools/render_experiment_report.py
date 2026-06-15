#!/usr/bin/env python3
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
CURATED = REPO_ROOT / "outputs_vllm_curated"
BY_MODEL = CURATED / "by_model"
ANALYSIS = CURATED / "analysis"
MARKDOWN_OUT = CURATED / "experiment_results.md"
JSON_OUT = CURATED / "experiment_results_summary.json"

MODELS = [
    ("qwen2.5vl-3b baseline", "Qwen2.5-VL-3B-Instruct"),
    ("qsgen300", "qwen25vl3b_qgen_ckpt300"),
    ("ckpt469", "qwen25vl3b_ckpt469_merged"),
    ("qwen3vl-4b", "Qwen3-VL-4B-Instruct"),
    ("qwen3vl4b_trained_ckpt152", "qwen3vl4b_trained_ckpt152"),
    ("qwen3vl4b_trained_ckpt152like_4gpu_ckpt200", "qwen3vl4b_trained_ckpt152like_4gpu_ckpt200"),
    ("qwen3vl4b_trained_ckpt152like_4gpu_ckpt400", "qwen3vl4b_trained_ckpt152like_4gpu_ckpt400"),
    ("qwen3vl4b_trained_ckpt152like_4gpu_ckpt606", "qwen3vl4b_trained_ckpt152like_4gpu_ckpt606"),
    ("qwen3vl4b_qgen_mix_virl39k_ckpt500", "qwen3vl4b_qgen_mix_virl39k_ckpt500"),
    ("qwen3vl4b_qgen_mix_virl39k_ckpt1000", "qwen3vl4b_qgen_mix_virl39k_ckpt1000"),
    ("qwen3vl4b_qgen_mix_virl39k_ckpt1500", "qwen3vl4b_qgen_mix_virl39k_ckpt1500"),
    ("qwen3vl4b_qgen_mix_virl39k_ckpt2000", "qwen3vl4b_qgen_mix_virl39k_ckpt2000"),
]

MODEL_ALIASES = {
    "qwen3vl4b_trained_ckpt152like_4gpu_ckpt200": ["qwen3vl4b_normal_vllm_ckpt200"],
    "qwen3vl4b_trained_ckpt152like_4gpu_ckpt400": ["qwen3vl4b_normal_vllm_ckpt400"],
    "qwen3vl4b_trained_ckpt152like_4gpu_ckpt606": ["qwen3vl4b_normal_vllm_ckpt606"],
    "qwen3vl4b_qgen_mix_virl39k_ckpt500": ["qwen3vl4b_qgen_vllm_ckpt500"],
    "qwen3vl4b_qgen_mix_virl39k_ckpt1000": ["qwen3vl4b_qgen_vllm_ckpt1000"],
}

BENCHMARKS = [
    "BLINK",
    "MMStar",
    "MMBench_DEV_EN",
    "VStarBench",
    "MathVista_MINI",
    "LogicVista",
    "CV-Bench-2D",
    "CV-Bench-3D",
]

FALLBACK_ROOTS = [
    CURATED / "qwen25_qgen_ckpt_missing" / "llm_only",
    CURATED / "qwen25vl3b_baseline_missing" / "llm_only",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def pct(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}%"


def read_overall(path: Path) -> float | None:
    df = pd.read_csv(path)
    if df.empty:
        return None
    if "Overall" in df.columns:
        value = float(df.iloc[0]["Overall"])
        return value * 100 if value <= 1.5 else value
    if "acc" in df.columns:
        return float(df.iloc[0]["acc"])
    return None


def candidate_stems(stem: str) -> list[str]:
    return [stem, *MODEL_ALIASES.get(stem, [])]


def score_candidates(stem: str, benchmark: str, llm_only: bool) -> list[Path]:
    patterns = ["*_score.csv"] if benchmark in {"MathVista_MINI", "LogicVista"} else ["*_acc.csv"]
    candidates: list[Path] = []
    for candidate_stem in candidate_stems(stem):
        roots = [BY_MODEL / candidate_stem / "scoring", *FALLBACK_ROOTS]
        for root in roots:
            if not root.exists():
                continue
            for pattern in patterns:
                for path in root.glob(f"**/{pattern}"):
                    if not path.exists():
                        continue
                    text = str(path)
                    if is_smoke_artifact(path):
                        continue
                    if candidate_stem not in text or benchmark not in text:
                        continue
                    if ("llm_only" in text) != llm_only:
                        continue
                    candidates.append(path)
    return sorted(
        set(candidates),
        key=lambda p: (
            0 if str(p).startswith(str(BY_MODEL)) else 1,
            -p.stat().st_mtime,
            len(str(p)),
        ),
    )


def result_candidates(stem: str, benchmark: str, llm_only: bool) -> list[Path]:
    candidates: list[Path] = []
    for candidate_stem in candidate_stems(stem):
        roots = [BY_MODEL / candidate_stem / "scoring", *FALLBACK_ROOTS]
        for root in roots:
            if not root.exists():
                continue
            for path in root.glob(f"**/*{benchmark}*.xlsx"):
                if not path.exists():
                    continue
                text = str(path)
                name = path.name
                if is_smoke_artifact(path):
                    continue
                if candidate_stem not in text:
                    continue
                if ("llm_only" in text) != llm_only:
                    continue
                if "_result" not in name and "gpt-" not in name:
                    continue
                candidates.append(path)
    return sorted(
        set(candidates),
        key=lambda p: (
            0 if str(p).startswith(str(BY_MODEL)) else 1,
            -p.stat().st_mtime,
            len(str(p)),
        ),
    )


def is_smoke_artifact(path: Path) -> bool:
    text = str(path).lower()
    return "first10" in text or "smoke" in text


def active_commands() -> list[str]:
    try:
        out = subprocess.check_output(["pgrep", "-af", "run_qwen|run_llm_only_eval|rerun_mmb_llm_judge"], text=True)
    except subprocess.CalledProcessError:
        return []
    return [line for line in out.splitlines() if "render_experiment_report.py" not in line]


def is_running(label: str, benchmark: str, method: str, commands: list[str]) -> bool:
    joined = "\n".join(commands)
    if method != "llm-only" and label == "qwen3vl-4b" and benchmark == "MathVista_MINI":
        return "qwen3vl4b_baseline_missing" in joined or "MathVista_MINI" in joined and "Qwen3-VL-4B-Instruct" in joined
    if label == "qwen3vl4b_trained_ckpt152" and benchmark == "MMBench_DEV_EN" and method == "llm-only":
        return "rerun_mmb_llm_judge_with_raw.py" in joined
    if method == "llm-only" and label in {"qsgen300", "ckpt469"}:
        if benchmark in joined and ("qwen25vl3b_qgen_ckpt300" in joined or "ckpt469" in joined):
            return True
        return "qwen25_qgen_ckpt_missing" in joined
    return False


def collect_score(label: str, stem: str, benchmark: str, method: str, commands: list[str]) -> dict:
    llm_only = method == "llm-only"
    raw_override = raw_ckpt152_mmb_score(label, benchmark, method)
    if raw_override is not None:
        return raw_override
    candidates = score_candidates(stem, benchmark, llm_only)
    value = None
    source = None
    if candidates:
        source = candidates[0]
        value = read_overall(source)
    status = "done" if value is not None else ("running" if is_running(label, benchmark, method, commands) else "missing")
    return {
        "model": label,
        "model_stem": stem,
        "benchmark": benchmark,
        "method": method,
        "accuracy": value,
        "status": status,
        "source": rel(source),
        "mtime": datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat() if source else "",
    }


def raw_ckpt152_mmb_score(label: str, benchmark: str, method: str) -> dict | None:
    if label != "qwen3vl4b_trained_ckpt152" or benchmark != "MMBench_DEV_EN" or method != "llm-only":
        return None
    raw = ANALYSIS / "qwen3vl4b_trained_ckpt152_mmbdev_llm_judge_raw_rerun" / "raw_llm_judge_outputs.jsonl"
    if not raw.exists():
        return None
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 1164:
        return None
    accuracy = sum(int(row["hit"]) for row in rows) / len(rows) * 100
    return {
        "model": label,
        "model_stem": "qwen3vl4b_trained_ckpt152",
        "benchmark": benchmark,
        "method": method,
        "accuracy": accuracy,
        "status": "done",
        "source": rel(raw),
        "mtime": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(),
    }


def load_diff_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    if "by_dataset" in obj:
        for dataset, data in obj["by_dataset"].items():
            rows.append(diff_summary(path, dataset, data.get("disagreements", []), data.get("shared_rows")))
    else:
        dataset = obj.get("dataset") or "MMBench_DEV_EN"
        rows.append(diff_summary(path, dataset, obj.get("disagreements", []), obj.get("shared_rows")))
    return rows


def diff_summary(path: Path, dataset: str, disagreements: list[dict], shared_rows=None) -> dict:
    normal_correct_llm_wrong = sum(1 for item in disagreements if item.get("difference_type") == "normal_correct_llm_wrong")
    normal_wrong_llm_correct = sum(1 for item in disagreements if item.get("difference_type") == "normal_wrong_llm_correct")
    model = "qwen3vl4b_trained_ckpt152" if "trained_ckpt152" in path.name else "qwen3vl-4b"
    return {
        "model": model,
        "benchmark": dataset,
        "shared": shared_rows,
        "disagreements": len(disagreements),
        "normal_correct_llm_wrong": normal_correct_llm_wrong,
        "normal_wrong_llm_correct": normal_wrong_llm_correct,
        "source": rel(path),
        "fresh_raw_rerun": False,
    }


def load_ckpt152_raw_mmb_diff() -> dict | None:
    raw = ANALYSIS / "qwen3vl4b_trained_ckpt152_mmbdev_llm_judge_raw_rerun" / "raw_llm_judge_outputs.jsonl"
    normal = BY_MODEL / "qwen3vl4b_trained_ckpt152" / "scoring" / "qwen3vl4b_trained_ckpt152_MMBench_DEV_EN_gpt-5.4-mini-2026-03-17_result.xlsx"
    if not raw.exists() or not normal.exists():
        return None
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 1164:
        return None
    llm_hits = {int(row["g_index"]): int(row["hit"]) for row in rows}
    df = pd.read_excel(normal)
    normal_hits = {int(row["index"]): int(row["hit"]) for _, row in df.iterrows()}
    keys = sorted(set(normal_hits) & set(llm_hits))
    diff = [key for key in keys if normal_hits[key] != llm_hits[key]]
    normal_correct_llm_wrong = sum(1 for key in diff if normal_hits[key] == 1 and llm_hits[key] == 0)
    normal_wrong_llm_correct = sum(1 for key in diff if normal_hits[key] == 0 and llm_hits[key] == 1)
    return {
        "model": "qwen3vl4b_trained_ckpt152",
        "benchmark": "MMBench_DEV_EN",
        "shared": len(keys),
        "disagreements": len(diff),
        "normal_correct_llm_wrong": normal_correct_llm_wrong,
        "normal_wrong_llm_correct": normal_wrong_llm_correct,
        "source": rel(raw),
        "fresh_raw_rerun": True,
    }


def norm_key(value) -> str:
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except Exception:
        pass
    return str(value)


def norm_hit(value) -> int | None:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes"}:
            return 1
        if lowered in {"false", "no"}:
            return 0
    try:
        return int(float(value))
    except Exception:
        return None


def read_hit_map(path: Path) -> dict[str, int] | None:
    df = pd.read_excel(path)
    columns = {column.lower(): column for column in df.columns}
    index_col = columns.get("index") or columns.get("pid") or columns.get("question_id")
    hit_col = columns.get("hit")
    if not index_col or not hit_col:
        return None
    hits = {}
    for _, row in df.iterrows():
        hit = norm_hit(row[hit_col])
        if hit is not None:
            hits[norm_key(row[index_col])] = hit
    return hits


def result_diff_summary(label: str, stem: str, benchmark: str) -> dict | None:
    # MathVista/LogicVista scoring workbooks do not consistently expose binary hit columns.
    if benchmark in {"MathVista_MINI", "LogicVista"}:
        return None
    normal_paths = result_candidates(stem, benchmark, llm_only=False)
    llm_paths = result_candidates(stem, benchmark, llm_only=True)
    if not normal_paths:
        return None
    normal_hits = read_hit_map(normal_paths[0])
    if normal_hits is None:
        return None
    fresh = None
    if label == "qwen3vl4b_trained_ckpt152" and benchmark == "MMBench_DEV_EN":
        fresh = load_ckpt152_raw_mmb_diff()
        if fresh:
            return fresh
    if not llm_paths:
        return None
    llm_hits = read_hit_map(llm_paths[0])
    if llm_hits is None:
        return None
    keys = sorted(set(normal_hits) & set(llm_hits))
    diff = [key for key in keys if normal_hits[key] != llm_hits[key]]
    normal_correct_llm_wrong = sum(1 for key in diff if normal_hits[key] == 1 and llm_hits[key] == 0)
    normal_wrong_llm_correct = sum(1 for key in diff if normal_hits[key] == 0 and llm_hits[key] == 1)
    return {
        "model": label,
        "benchmark": benchmark,
        "shared": len(keys),
        "disagreements": len(diff),
        "normal_correct_llm_wrong": normal_correct_llm_wrong,
        "normal_wrong_llm_correct": normal_wrong_llm_correct,
        "source": f"{rel(normal_paths[0])} vs {rel(llm_paths[0])}",
        "fresh_raw_rerun": False,
    }


def collect_diffs() -> list[dict]:
    by_key = {}
    rows = []
    rows.extend(load_diff_json(ANALYSIS / "qwen3vl4b_baseline_vllm_mmbdev_normal_vs_llm_diff.json"))
    rows.extend(load_diff_json(ANALYSIS / "qwen3vl4b_trained_ckpt152_vllm_normal_vs_llm_diff.json"))
    for row in rows:
        by_key[(row["model"], row["benchmark"])] = row
    for label, stem in MODELS:
        for benchmark in BENCHMARKS:
            computed = result_diff_summary(label, stem, benchmark)
            if computed is not None:
                by_key[(label, benchmark)] = computed
    fresh = load_ckpt152_raw_mmb_diff()
    if fresh:
        by_key[(fresh["model"], fresh["benchmark"])] = fresh
    return sorted(by_key.values(), key=lambda row: (row["model"], row["benchmark"]))


def md_cell(value) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def md_row(values: list) -> str:
    return "| " + " | ".join(md_cell(value) for value in values) + " |"


def md_header(values: list[str]) -> list[str]:
    return [
        md_row(values),
        "| " + " | ".join("---" for _ in values) + " |",
    ]


def render_markdown(scores: list[dict], diffs: list[dict], commands: list[str]) -> str:
    grouped: dict[tuple[str, str], dict[str, dict]] = {}
    for row in scores:
        grouped.setdefault((row["model"], row["benchmark"]), {})[row["method"]] = row
    diff_map = {(row["model"], row["benchmark"]): row for row in diffs}

    score_lines = md_header([
        "Model",
        "Benchmark",
        "Normal matching",
        "LLM-only judge",
        "Disagreements",
        "Normal correct / LLM wrong",
        "Normal wrong / LLM correct",
        "Normal source",
        "LLM-only source",
    ])
    for model, _stem in MODELS:
        for benchmark in BENCHMARKS:
            normal = grouped[(model, benchmark)]["normal"]
            llm = grouped[(model, benchmark)]["llm-only"]
            diff = diff_map.get((model, benchmark), {})
            def value(row):
                if row["status"] == "done":
                    return pct(row["accuracy"])
                return row["status"]
            score_lines.append(md_row([
                model,
                benchmark,
                value(normal),
                value(llm),
                diff.get("disagreements", ""),
                diff.get("normal_correct_llm_wrong", ""),
                diff.get("normal_wrong_llm_correct", ""),
                normal["source"],
                llm["source"],
            ]))

    diff_lines = md_header([
        "Model",
        "Benchmark",
        "Shared rows",
        "Disagreements",
        "Normal correct / LLM wrong",
        "Normal wrong / LLM correct",
        "Fresh raw rerun",
        "Source",
    ])
    for row in diffs:
        diff_lines.append(md_row([
            row["model"],
            row["benchmark"],
            "" if row.get("shared") is None else row["shared"],
            row["disagreements"],
            row["normal_correct_llm_wrong"],
            row["normal_wrong_llm_correct"],
            "yes" if row.get("fresh_raw_rerun") else "no",
            row["source"],
        ]))

    active_lines = [f"- `{cmd}`" for cmd in commands] or ["- None detected"]
    return "\n".join([
        "# VLMEvalKit VLLM Experiment Results",
        "",
        f"Generated: {now_utc()}. Accuracies are percentages. Status values are derived from result files and active local processes.",
        "",
        "## Accuracy Table",
        "",
        *score_lines,
        "",
        "## Normal vs LLM-only Disagreement Counts",
        "",
        *diff_lines,
        "",
        "## Active Evaluation Processes",
        "",
        *active_lines,
        "",
    ])


def main() -> None:
    commands = active_commands()
    scores = []
    for label, stem in MODELS:
        for benchmark in BENCHMARKS:
            for method in ["normal", "llm-only"]:
                scores.append(collect_score(label, stem, benchmark, method, commands))
    diffs = collect_diffs()
    payload = {
        "generated_at": now_utc(),
        "scores": scores,
        "disagreements": diffs,
        "active_processes": commands,
        "markdown": rel(MARKDOWN_OUT),
    }
    CURATED.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    MARKDOWN_OUT.write_text(render_markdown(scores, diffs, commands), encoding="utf-8")
    print(f"Wrote {rel(MARKDOWN_OUT)}")
    print(f"Wrote {rel(JSON_OUT)}")


if __name__ == "__main__":
    main()
