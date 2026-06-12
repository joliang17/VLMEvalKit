import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("outputs_vllm_curated")
DEST_ROOT = ROOT / "by_model"
SKIP_PARTS = {"analysis", "archive", "by_model", "configs", "logs", "batch_logs"}
MANIFEST = DEST_ROOT / "organization_manifest.json"
ARCHIVE_ROOT = ROOT / "archive" / "organizer_conflicts"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_result_artifact(path):
    if path.is_symlink():
        return False
    if path.suffix.lower() not in {".xlsx", ".csv", ".pkl"}:
        return False
    if any(part in SKIP_PARTS for part in path.parts):
        return False
    if path.name == "manifest.csv" or path.name == "quarantine_manifest.csv":
        return False
    return True


def classify(path):
    name = path.name
    if "_llm_only" in name:
        return "scoring"
    if "_gpt-" in name:
        return "scoring"
    if name.endswith("_acc.csv") or name.endswith("_score.csv"):
        return "scoring"
    if "_result." in name:
        return "scoring"
    return "results"


def model_name_for(path):
    stem = path.stem
    markers = [
        "_llm_only",
        "_gpt-",
        "_acc",
        "_score",
    ]
    cut = len(stem)
    for marker in markers:
        idx = stem.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    base = stem[:cut]
    datasets = [
        "MMBench_DEV_EN",
        "MathVista_MINI",
        "CV-Bench-2D",
        "CV-Bench-3D",
        "MMStar",
        "BLINK",
    ]
    for dataset in datasets:
        token = "_" + dataset
        if token in base:
            return base.split(token)[0]
    parts = path.parts
    for i, part in enumerate(parts):
        if part.startswith("T2026") and i > 0:
            return parts[i - 1]
    return base


def unique_destination(dest):
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    idx = 2
    while True:
        candidate = parent / f"{stem}__dup{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def archive_destination(src):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ARCHIVE_ROOT / stamp / src.relative_to(ROOT)


def main():
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    candidates = sorted(p for p in ROOT.rglob("*") if p.is_file() and is_result_artifact(p))
    by_name_hash = {}

    for src in candidates:
        if not src.exists():
            continue
        model = model_name_for(src)
        bucket = classify(src)
        dest_dir = DEST_ROOT / model / bucket
        dest_dir.mkdir(parents=True, exist_ok=True)
        digest = sha256(src)
        key = (model, bucket, src.name, digest)
        preferred_dest = dest_dir / src.name

        if key in by_name_hash:
            src.unlink()
            records.append(
                {
                    "action": "removed_duplicate",
                    "src": str(src),
                    "dest": str(by_name_hash[key]),
                    "model": model,
                    "bucket": bucket,
                    "sha256": digest,
                }
            )
            continue

        if preferred_dest.exists():
            existing_digest = sha256(preferred_dest)
            if existing_digest == digest:
                src.unlink()
                by_name_hash[key] = preferred_dest
                records.append(
                    {
                        "action": "removed_duplicate",
                        "src": str(src),
                        "dest": str(preferred_dest),
                        "model": model,
                        "bucket": bucket,
                        "sha256": digest,
                    }
                )
                continue
            dest = archive_destination(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            by_name_hash[key] = preferred_dest
            records.append(
                {
                    "action": "archived_conflict",
                    "src": str(src),
                    "dest": str(dest),
                    "canonical": str(preferred_dest),
                    "model": model,
                    "bucket": bucket,
                    "sha256": digest,
                    "canonical_sha256": existing_digest,
                }
            )
            continue
        else:
            dest = preferred_dest

        shutil.move(str(src), str(dest))
        by_name_hash[key] = dest
        records.append(
            {
                "action": "moved",
                "src": str(src),
                "dest": str(dest),
                "model": model,
                "bucket": bucket,
                "sha256": digest,
            }
        )

    for src in sorted(DEST_ROOT.glob("*/*/*")):
        if not src.is_file() or src.name == MANIFEST.name:
            continue
        current_bucket = src.parent.name
        wanted_bucket = classify(src)
        if current_bucket == wanted_bucket:
            continue
        model_dir = src.parent.parent
        dest = model_dir / wanted_bucket / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(src)
        if dest.exists():
            if sha256(dest) == digest:
                src.unlink()
                action = "removed_duplicate"
            else:
                canonical = dest
                dest = archive_destination(src)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
                action = "archived_conflict"
        else:
            shutil.move(str(src), str(dest))
            action = "moved"
        records.append(
            {
                "action": action,
                "src": str(src),
                "dest": str(dest),
                "canonical": str(canonical) if action == "archived_conflict" else "",
                "model": model_dir.name,
                "bucket": wanted_bucket,
                "sha256": digest,
            }
        )

    MANIFEST.write_text(json.dumps(records, indent=2), encoding="utf-8")
    moved = sum(1 for r in records if r["action"] == "moved")
    removed = sum(1 for r in records if r["action"] == "removed_duplicate")
    print(f"moved={moved} removed_duplicates={removed} manifest={MANIFEST}")


if __name__ == "__main__":
    main()
