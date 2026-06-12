#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CURATED = REPO_ROOT / "outputs_vllm_curated"
BY_MODEL = CURATED / "by_model"
ARCHIVE_ROOT = CURATED / "archive" / "result_artifact_cleanup"

ACTIVE_PATTERNS = [
    "python .*run_qwen",
    "python .*tools/run_llm_only_eval.py",
    "python .*tools/rerun_mmb_llm_judge",
    "python .*tools/rerun_failed_llm_judge",
    "run.py --config .*outputs",
    "torchrun .*run.py",
]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def active_jobs() -> list[dict]:
    own = os.getpid()
    jobs = []
    seen = set()
    for pattern in ACTIVE_PATTERNS:
        try:
            output = subprocess.check_output(["pgrep", "-af", pattern], text=True)
        except subprocess.CalledProcessError:
            continue
        for line in output.splitlines():
            parts = line.split(maxsplit=1)
            if not parts:
                continue
            pid = int(parts[0])
            cmd = parts[1] if len(parts) > 1 else ""
            if pid == own or pid in seen or "clean_curated_result_artifacts.py" in cmd:
                continue
            seen.add(pid)
            jobs.append({"pid": pid, "cmd": cmd})
    return jobs


def canonical_for(path: Path) -> Path | None:
    name = path.name
    if ".before_failed_llm_rerun." in name:
        return path.with_name(name.replace(".before_failed_llm_rerun.initial_failed_llm_rerun", ""))
    dup = re.search(r"__dup\d+(?=\.[^.]+$)", name)
    if dup:
        return path.with_name(name[: dup.start()] + name[dup.end() :])
    smoke = re.search(r"_first(?:10|100)(?=(_llm_only|_gpt-|_acc|\.|$))", name)
    if smoke:
        return path.with_name(name[: smoke.start()] + name[smoke.end() :])
    return None


def reason_for(path: Path) -> str | None:
    name = path.name
    if ".before_failed_llm_rerun." in name:
        return "superseded_failed_llm_rerun_backup"
    if re.search(r"__dup\d+(?=\.[^.]+$)", name):
        return "duplicate_name_variant"
    if "first10" in name or "first100" in name:
        return "smoke_or_sample_artifact"
    return None


def table_equal(left: Path, right: Path) -> bool | None:
    if left.suffix.lower() not in {".csv", ".xlsx"} or left.suffix.lower() != right.suffix.lower():
        return None
    try:
        import pandas as pd

        if left.suffix.lower() == ".csv":
            return pd.read_csv(left).equals(pd.read_csv(right))
        return pd.read_excel(left).equals(pd.read_excel(right))
    except Exception:
        return None


def compare_to_canonical(path: Path, canonical: Path | None) -> str:
    if canonical is None:
        return "no_canonical_rule"
    if not canonical.exists():
        return "canonical_missing"
    if sha256(path) == sha256(canonical):
        return "byte_identical"
    equal = table_equal(path, canonical)
    if equal is True:
        return "table_identical"
    if equal is False:
        return "content_differs"
    return "hash_differs"


def candidate_files() -> list[Path]:
    if not BY_MODEL.exists():
        return []
    files = []
    for path in sorted(BY_MODEL.glob("*/*/*")):
        if not path.is_file():
            continue
        if reason_for(path):
            files.append(path)
    return files


def plan_moves(archive_dir: Path) -> list[dict]:
    rows = []
    for path in candidate_files():
        reason = reason_for(path)
        canonical = canonical_for(path)
        archive_path = archive_dir / path.relative_to(REPO_ROOT)
        rows.append(
            {
                "action": "archive",
                "reason": reason,
                "source": rel(path),
                "destination": rel(archive_path),
                "canonical": rel(canonical) if canonical else "",
                "comparison": compare_to_canonical(path, canonical),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return rows


def apply_moves(rows: list[dict], manifest: Path) -> None:
    for row in rows:
        source = REPO_ROOT / row["source"]
        destination = REPO_ROOT / row["destination"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive superseded curated result artifacts.")
    parser.add_argument("--apply", action="store_true", help="Move files into the archive.")
    parser.add_argument("--allow-active", action="store_true", help="Allow cleanup while eval processes are active.")
    args = parser.parse_args()

    archive_dir = ARCHIVE_ROOT / utc_stamp()
    manifest = archive_dir / "cleanup_manifest.json"
    rows = plan_moves(archive_dir)

    jobs = active_jobs()
    if args.apply and jobs and not args.allow_active:
        print("Active evaluation or judge processes detected; refusing to apply cleanup.")
        for job in jobs:
            print(f"  {job['pid']}: {job['cmd']}")
        raise SystemExit(2)

    print(f"planned_moves={len(rows)}")
    for row in rows:
        print(f"{row['reason']}: {row['source']} -> {row['destination']} ({row['comparison']})")

    if args.apply:
        apply_moves(rows, manifest)
        print(f"manifest={rel(manifest)}")
    else:
        print("dry_run=true")


if __name__ == "__main__":
    main()
