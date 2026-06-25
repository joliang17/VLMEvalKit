import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("outputs_vllm_curated")
DEST_ROOT = ROOT / "by_model"
SKIP_PARTS = {"analysis", "archive", "by_model", "configs", "logs", "batch_logs"}
MANIFEST = DEST_ROOT / "organization_manifest.json"
ARCHIVE_ROOT = ROOT / "archive" / "organizer_conflicts"
MODEL_ALIASES = {
    "qwen3vl4b_normal_vllm_ckpt200": "qwen3vl4b_trained_ckpt152like_4gpu_ckpt200",
    "qwen3vl4b_normal_vllm_ckpt400": "qwen3vl4b_trained_ckpt152like_4gpu_ckpt400",
    "qwen3vl4b_normal_vllm_ckpt606": "qwen3vl4b_trained_ckpt152like_4gpu_ckpt606",
    "qwen3vl4b_qgen_vllm_ckpt500": "qwen3vl4b_qgen_mix_virl39k_ckpt500",
    "qwen3vl4b_qgen_vllm_ckpt1000": "qwen3vl4b_qgen_mix_virl39k_ckpt1000",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_result_artifact(path):
    if path.is_symlink():
        return False
    suffix = path.suffix.lower()
    if suffix not in {".xlsx", ".csv", ".pkl"}:
        return False
    if suffix == ".pkl" and "_gpt-" not in path.name and "_llm_only" not in path.name:
        return False
    if any(part in SKIP_PARTS for part in path.parts):
        return False
    if path.name == "manifest.csv" or path.name == "quarantine_manifest.csv":
        return False
    return True


def active_work_dirs():
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True)
    except Exception:
        return []
    roots = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_text, _, cmdline = line.partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if "organize_curated_by_model.py" in cmdline:
            continue
        try:
            parts = shlex.split(cmdline)
        except ValueError:
            continue
        if "run.py" in cmdline and "--work-dir" in parts:
            for idx, part in enumerate(parts[:-1]):
                if part == "--work-dir":
                    path = Path(parts[idx + 1]).resolve()
                    try:
                        path.relative_to(ROOT.resolve())
                    except ValueError:
                        continue
                    roots.append(path)
        if "run_tiktok_llm_judge_batch.py" in cmdline:
            try:
                raw_env = Path(f"/proc/{pid}/environ").read_bytes()
            except OSError:
                continue
            env = {}
            for item in raw_env.split(b"\0"):
                if b"=" not in item:
                    continue
                key, value = item.split(b"=", 1)
                env[key.decode(errors="ignore")] = value.decode(errors="ignore")
            work_dir = env.get("WORK_DIR")
            if not work_dir:
                continue
            path = Path(work_dir).resolve()
            try:
                path.relative_to(ROOT.resolve())
            except ValueError:
                continue
            roots.append(path)
    return sorted(set(roots), key=lambda p: len(str(p)), reverse=True)


def is_under(path, root):
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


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
        "VStarBench",
        "MathVista_MINI",
        "LogicVista",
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


def canonical_model(model):
    return MODEL_ALIASES.get(model, model)


def canonical_artifact_name(name):
    for alias, canonical in MODEL_ALIASES.items():
        if name == alias or name.startswith(alias + "_"):
            return canonical + name[len(alias):]
    return name


def organize_file(src, records, by_name_hash):
    model = canonical_model(model_name_for(src))
    bucket = classify(src)
    dest_dir = DEST_ROOT / model / bucket
    dest_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256(src)
    dest_name = canonical_artifact_name(src.name)
    key = (model, bucket, dest_name, digest)
    preferred_dest = dest_dir / dest_name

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
        return

    if preferred_dest.exists():
        existing_digest = sha256(preferred_dest)
        if existing_digest == digest:
            if src != preferred_dest:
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
            return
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
        return

    shutil.move(str(src), str(preferred_dest))
    by_name_hash[key] = preferred_dest
    records.append(
        {
            "action": "moved",
            "src": str(src),
            "dest": str(preferred_dest),
            "model": model,
            "bucket": bucket,
            "sha256": digest,
        }
    )


def main():
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    active_roots = active_work_dirs()
    if active_roots:
        print("[skip] active work dirs:")
        for root in active_roots:
            print(f"  {root}")
    candidates = sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and is_result_artifact(p)
        and not any(is_under(p, root) for root in active_roots)
    )
    by_name_hash = {}

    for src in candidates:
        if not src.exists():
            continue
        organize_file(src, records, by_name_hash)

    for src in sorted(DEST_ROOT.glob("*/*/*")):
        if not src.is_file() or src.name == MANIFEST.name:
            continue
        current_bucket = src.parent.name
        wanted_bucket = classify(src)
        model_dir = src.parent.parent
        wanted_model = canonical_model(model_dir.name)
        wanted_name = canonical_artifact_name(src.name)
        if current_bucket == wanted_bucket and model_dir.name == wanted_model and src.name == wanted_name:
            continue
        dest = DEST_ROOT / wanted_model / wanted_bucket / wanted_name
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

    for directory in sorted((p for p in DEST_ROOT.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            pass

    MANIFEST.write_text(json.dumps(records, indent=2), encoding="utf-8")
    moved = sum(1 for r in records if r["action"] == "moved")
    removed = sum(1 for r in records if r["action"] == "removed_duplicate")
    print(f"moved={moved} removed_duplicates={removed} manifest={MANIFEST}")


if __name__ == "__main__":
    main()
