#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from vlmeval.dataset.utils.judge_util import build_judge
from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item, eval_circular_group, report_acc
from vlmeval.smp import dump, load


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "outputs_vllm_curated" / "analysis" / "failed_llm_rerun_repair"
OLD_FALLBACK = "Failed to predict, thus randomly generate one"
NEW_FALLBACK = "Failed to predict after"
API_FAILURE = "Failed to obtain answer via API"
JUDGE = "gpt-5.4-mini-2026-03-17"
PROVIDER = "tiktok_azure"


def now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_key_conf(env: dict[str, str]) -> None:
    default_conf = REPO_ROOT.parent / "config" / "key.conf"
    conf = Path(env.get("KEY_CONF", str(default_conf)))
    if not conf.exists():
        return
    for raw in conf.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def active_commands() -> list[str]:
    try:
        out = subprocess.check_output(["pgrep", "-af", "run_qwen|run_llm_only_eval|run.py"], text=True)
    except subprocess.CalledProcessError:
        return []
    ignored = [
        "rerun_failed_llm_judge_samples.py",
        "/opt/tiger/arnold/arnold_entrypoint",
    ]
    return [line for line in out.splitlines() if not any(token in line for token in ignored)]


def wait_for_inactive(poll_seconds: int) -> list[str]:
    while True:
        active = active_commands()
        if not active:
            return []
        print("Waiting for active evaluation processes before patching:", flush=True)
        for line in active:
            print(line, flush=True)
        import time
        time.sleep(poll_seconds)


def scan_result_files() -> list[Path]:
    roots = [
        REPO_ROOT / "outputs",
        REPO_ROOT / "outputs_vllm_curated" / "by_model",
    ]
    files = []
    for root in roots:
        if root.exists():
            files.extend(root.glob("**/*llm_only*_result.xlsx"))
    return sorted(set(files))


def old_fallback_mask(df: pd.DataFrame) -> pd.Series:
    if "log" not in df:
        return pd.Series([False] * len(df), index=df.index)
    return df["log"].astype(str).str.contains(OLD_FALLBACK, regex=False)


def infer_dataset(path: Path) -> str:
    text = path.name
    for dataset in ["MMBench_DEV_EN", "MathVista_MINI", "CV-Bench-2D", "CV-Bench-3D", "MMStar", "BLINK"]:
        if dataset in text:
            return dataset
    raise ValueError(f"Cannot infer dataset from {path}")


def strip_result_suffix(path: Path) -> str:
    return re.sub(r"_gpt-[^/]+_result$", "", path.stem)


def pkl_path_for(result_xlsx: Path) -> Path:
    return result_xlsx.with_suffix(".pkl")


def acc_path_for(result_xlsx: Path) -> Path:
    prefix = strip_result_suffix(result_xlsx)
    return result_xlsx.with_name(prefix + "_acc.csv")


def same_dir_prediction(result_xlsx: Path) -> Path | None:
    pred = result_xlsx.with_name(strip_result_suffix(result_xlsx) + ".xlsx")
    return pred if pred.exists() else None


def curated_prediction(result_xlsx: Path, dataset: str) -> Path | None:
    parts = result_xlsx.parts
    if "by_model" not in parts:
        return None
    idx = parts.index("by_model")
    if len(parts) <= idx + 1:
        return None
    model = parts[idx + 1]
    results_dir = REPO_ROOT / "outputs_vllm_curated" / "by_model" / model / "results"
    if not results_dir.exists():
        return None
    matches = sorted(results_dir.glob(f"*{dataset}*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def prediction_file_for(result_xlsx: Path, dataset: str) -> Path | None:
    return same_dir_prediction(result_xlsx) or curated_prediction(result_xlsx, dataset)


def normalize_key(value) -> str:
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except Exception:
        pass
    return str(value)


def normalize_hit(value) -> int:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes"}:
            return 1
        if lowered in {"false", "no"}:
            return 0
    return int(float(value))


def build_gt_item(row: pd.Series) -> pd.Series:
    item = row.copy()
    if "GT" not in item:
        if "answer" in item and not pd.isna(item["answer"]):
            item["GT"] = item["answer"]
        elif "answer_option" in item and not pd.isna(item["answer_option"]):
            item["GT"] = item["answer_option"]
    return item


def rerun_item(model, row: pd.Series, dataset: str) -> dict:
    item = build_gt_item(row)
    res = extract_answer_from_item(model, item, dataset_name=dataset)
    opt, match_log = res["opt"], res["log"]
    gt = item.get("GT")
    hit = int(opt == gt)
    if hit:
        log = f"Match Log: {match_log}. "
    else:
        log = f"Match Log: {match_log}. "
    failed = OLD_FALLBACK in str(match_log) or NEW_FALLBACK in str(match_log) or API_FAILURE in str(match_log)
    return dict(opt=opt, hit=hit, log=log, fallback_failed=failed)


def is_circular_dataset(dataset: str) -> bool:
    return dataset.lower() in {"mmbench_dev_en"} or "mmbench" in dataset.lower()


def prepare_pred_df(pred_df: pd.DataFrame) -> pd.DataFrame:
    data = pred_df.copy()
    for key in list(data.keys()):
        data[key.lower() if key not in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") else key] = data.pop(key)
    if "index" in data:
        data["index"] = [int(x) for x in data["index"]]
    if "g_index" not in data and "index" in data:
        data["g_index"] = [int(x % 1000000) for x in data["index"]]
    if "GT" not in data:
        if "answer" in data:
            data["GT"] = data["answer"]
        elif "answer_option" in data:
            data["GT"] = data["answer_option"]
    if "prediction" in data:
        data["prediction"] = [str(x) for x in data["prediction"]]
    return data


def rerun_circular_group(model, pred_df: pd.DataFrame, key: str, dataset: str) -> dict:
    data = prepare_pred_df(pred_df)
    g_index = int(float(key)) % 1000000
    group = data[data["g_index"] == g_index]
    if len(group) == 0:
        raise KeyError(f"No circular group found for g_index={g_index}")
    result = eval_circular_group(model, group, dataset_name=dataset)
    log = result["log"]
    failed = OLD_FALLBACK in str(log) or NEW_FALLBACK in str(log) or API_FAILURE in str(log)
    return dict(hit=int(result["hit"]), log=log, fallback_failed=failed)


def patch_pkl_entry(cache: dict, key: str, hit: int, log: str) -> None:
    if key in cache:
        cache[key] = dict(hit=hit, log=log)
        return
    try:
        int_key = int(key)
        if int_key in cache:
            cache[int_key] = dict(hit=hit, log=log)
            return
    except Exception:
        pass
    cache[key] = dict(hit=hit, log=log)


def backup(path: Path, tag: str) -> Path | None:
    if not path.exists():
        return None
    backup_path = path.with_name(f"{path.stem}.before_failed_llm_rerun.{tag}{path.suffix}")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)
    return backup_path


def recompute_acc(result_df: pd.DataFrame, acc_path: Path) -> None:
    if "hit" not in result_df:
        return
    acc = report_acc(result_df.copy())
    dump(acc, str(acc_path))


def repair_file(args, result_xlsx: Path, model) -> dict:
    dataset = infer_dataset(result_xlsx)
    result_df = load(str(result_xlsx))
    mask = old_fallback_mask(result_df)
    indices = list(result_df[mask].index)
    if args.limit:
        indices = indices[: args.limit]
    pred_file = prediction_file_for(result_xlsx, dataset)
    pred_df = load(str(pred_file)) if pred_file else result_df
    pred_map = {normalize_key(row["index"]): row for _, row in pred_df.iterrows() if "index" in pred_df}
    pkl_path = pkl_path_for(result_xlsx)
    acc_path = acc_path_for(result_xlsx)
    cache = load(str(pkl_path)) if pkl_path.exists() else {}

    summary = dict(
        result_file=rel(result_xlsx),
        prediction_file=rel(pred_file) if pred_file else "",
        pkl_file=rel(pkl_path) if pkl_path.exists() else "",
        acc_file=rel(acc_path),
        dataset=dataset,
        candidates=len(indices),
        attempted=0,
        patched=0,
        still_failed=0,
        skipped=0,
    )
    if args.dry_run or not indices:
        return summary

    tag = args.backup_tag or now_tag()
    backups = [backup(result_xlsx, tag), backup(pkl_path, tag), backup(acc_path, tag)]
    audit_path = OUT_ROOT / f"{result_xlsx.stem}.audit.{tag}.jsonl"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    with audit_path.open("a", encoding="utf-8") as audit:
        for row_idx in indices:
            old_row = result_df.loc[row_idx]
            key = normalize_key(old_row["index"])
            rerun_row = pred_map.get(key, old_row)
            old_hit = normalize_hit(old_row["hit"])
            old_log = str(old_row["log"])
            summary["attempted"] += 1
            try:
                if is_circular_dataset(dataset):
                    new = rerun_circular_group(model, pred_df, key, dataset)
                else:
                    new = rerun_item(model, rerun_row, dataset)
                should_patch = not new["fallback_failed"]
            except Exception as err:
                new = dict(error=f"{type(err).__name__}: {err}", fallback_failed=True)
                should_patch = False

            record = dict(
                result_file=rel(result_xlsx),
                index=key,
                old_hit=old_hit,
                old_log=old_log,
                new_result=new,
                patched=bool(should_patch),
            )
            audit.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit.flush()

            if should_patch:
                result_df.at[row_idx, "hit"] = new["hit"]
                result_df.at[row_idx, "log"] = new["log"]
                patch_pkl_entry(cache, key, new["hit"], new["log"])
                summary["patched"] += 1
            else:
                summary["still_failed"] += 1

    dump(result_df, str(result_xlsx))
    if pkl_path.exists():
        dump(cache, str(pkl_path))
    recompute_acc(result_df, acc_path)
    summary["audit_file"] = rel(audit_path)
    summary["backups"] = [rel(x) for x in backups if x is not None]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Limit candidates per file.")
    parser.add_argument("--file", action="append", default=[], help="Specific result xlsx to repair.")
    parser.add_argument("--judge", default=JUDGE)
    parser.add_argument("--provider", default=PROVIDER)
    parser.add_argument("--retry", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--backup-tag", default="")
    parser.add_argument("--ignore-active", action="store_true")
    parser.add_argument("--wait-active", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=120)
    args = parser.parse_args()

    active = wait_for_inactive(args.poll_seconds) if args.wait_active and not args.dry_run else active_commands()
    if active and not args.dry_run and not args.ignore_active:
        print("Active evaluation processes detected; rerun with --ignore-active to patch anyway.", file=sys.stderr)
        for line in active:
            print(line, file=sys.stderr)
        raise SystemExit(2)

    env = os.environ.copy()
    load_key_conf(env)
    os.environ.update({k: v for k, v in env.items() if k not in os.environ})
    os.environ["VLMEVAL_MCQ_LLM_ONLY"] = "1"

    files = [Path(x) for x in args.file] if args.file else scan_result_files()
    files = [x for x in files if x.exists()]
    selected = []
    for path in files:
        try:
            df = pd.read_excel(path, usecols=lambda c: c in {"index", "hit", "log"})
        except Exception:
            continue
        count = int(old_fallback_mask(df).sum())
        if count:
            selected.append((path, count))

    if args.dry_run:
        print(json.dumps(
            dict(
                dry_run=True,
                active_processes=active,
                files=[dict(file=rel(path), candidates=count) for path, count in selected],
                total_candidates=sum(count for _, count in selected),
            ),
            ensure_ascii=False,
            indent=2,
        ))
        return

    model = build_judge(model=args.judge, provider=args.provider, retry=args.retry, timeout=args.timeout)
    summaries = [repair_file(args, path, model) for path, _ in selected]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_ROOT / f"summary.{now_tag()}.json"
    summary_path.write_text(json.dumps(dict(files=summaries), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(summary=rel(summary_path), files=summaries), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
