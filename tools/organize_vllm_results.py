#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = REPO_ROOT / 'outputs_vllm_curated'
DEFAULT_CURATED = REPO_ROOT / 'outputs_vllm_curated'
DEFAULT_QUARANTINE = REPO_ROOT / 'outputs_quarantine_non_vllm'

ACTIVE_PATTERNS = [
    'python scripts/run_qwen',
    'python .*tools/run_llm_only_eval.py',
    'run.py --config .*outputs_vllm_curated/',
    'torchrun .*run.py',
]

KEEP_ROOTS = [
    'qwen25vl3b_dynamic_gpu_queue',
    'qwen25vl3b_baseline_missing',
    'qwen25_qgen_ckpt_missing',
    'qwen25vl3b_qgen_ckpt300_vllm_gpu3',
    'qwen3vl_4b_instruct_vllm_gpu1',
    'qwen3vl_4b_instruct_vllm_mmbdev_gpu1',
    'qwen3vl_4b_instruct_vllm_mathvista_gpu2',
    'qwen3vl4b_trained_ckpt152_blink_mmbdev_vllm_gpu2',
    'qwen3vl4b_trained_latest_mathvista_gpu3',
    'qwen3vl4b_trained_latest',
]

KEEP_SUBTREES = [
    'llm_only_qwen25_three_models/qgen300',
    'qwen3vl4b_baseline_missing',
]

QUARANTINE_SUBTREES = [
    'llm_only_qwen25_three_models/baseline',
    'llm_only_qwen25_three_models/ckpt469',
]

QUARANTINE_ROOTS = [
    'llm_only_existing_judge_queue',
    'llm_only_pending_direct',
    'llm_only_pending_watch',
    'Qwen2.5-VL-3B-Instruct',
    'qwen25vl3b_ckpt469_merged',
    'qwen3vl_4b_instruct',
]


def utc_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def rel(path, root=REPO_ROOT):
    path = Path(path)
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def pgrep(pattern):
    try:
        output = subprocess.check_output(['pgrep', '-af', pattern], text=True)
    except subprocess.CalledProcessError:
        return []
    own = os.getpid()
    rows = []
    for line in output.splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        pid = int(parts[0])
        if pid == own:
            continue
        rows.append((pid, parts[1] if len(parts) > 1 else ''))
    return rows


def active_jobs():
    jobs = []
    seen = set()
    for pattern in ACTIVE_PATTERNS:
        for pid, cmd in pgrep(pattern):
            if pid in seen:
                continue
            seen.add(pid)
            jobs.append((pid, cmd))
    return jobs


def iter_files(path):
    path = Path(path)
    if path.is_file():
        yield path
    elif path.is_dir():
        for item in sorted(path.rglob('*')):
            if item.is_file():
                yield item


def has_vllm_config(path):
    root = Path(path)
    for cfg in root.rglob('*.json'):
        try:
            data = json.loads(cfg.read_text(encoding='utf-8'))
        except Exception:
            continue
        text = json.dumps(data)
        if '"use_vllm": true' in text or '"use_vllm":true' in text:
            return True, cfg
    return False, None


def read_metric(path):
    path = Path(path)
    if not path.name.endswith(('_acc.csv', '_score.csv')):
        return '', ''
    try:
        with path.open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
    except Exception:
        return '', ''
    if not rows:
        return '', ''
    first = rows[0]
    if first.get('Overall'):
        return 'Overall', first['Overall']
    for row in rows:
        if row.get('Task&Skill') == 'Overall' and row.get('acc'):
            return 'Task&Skill=Overall|acc', row['acc']
    for key, value in first.items():
        if 'Overall' in key and value not in (None, ''):
            return key, value
    return '', ''


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def copy_tree(source, curated, outputs, dry_run):
    rows = []
    for file in iter_files(source):
        dest = curated / file.relative_to(outputs)
        metric_name, metric_value = read_metric(file)
        rows.append({
            'action': 'copy_keep',
            'source': rel(file),
            'destination': rel(dest),
            'reason': 'confirmed_vllm_or_vllm_derived',
            'bytes': file.stat().st_size,
            'metric_name': metric_name,
            'metric_value': metric_value,
        })
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, dest)
    return rows


def move_tree(source, quarantine, outputs, dry_run, reason):
    rows = []
    if not source.exists():
        return rows
    for file in iter_files(source):
        dest = quarantine / file.relative_to(outputs)
        metric_name, metric_value = read_metric(file)
        rows.append({
            'action': 'quarantine',
            'source': rel(file),
            'destination': rel(dest),
            'reason': reason,
            'bytes': file.stat().st_size,
            'metric_name': metric_name,
            'metric_value': metric_value,
        })
    if not dry_run:
        dest_root = quarantine / source.relative_to(outputs)
        dest_root.parent.mkdir(parents=True, exist_ok=True)
        if dest_root.exists():
            shutil.rmtree(dest_root)
        shutil.move(str(source), str(dest_root))
    return rows


def render_summary(curated, manifest_rows):
    metrics = [
        row for row in manifest_rows
        if row['action'] == 'copy_keep' and row['metric_name'] and row['metric_value']
    ]
    lines = [
        '# Curated VLLM Results',
        '',
        f'Generated: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}',
        '',
        'This directory contains confirmed VLLM inference outputs and judge/rejudge results derived from those VLLM predictions.',
        '',
        '| Metric file | Metric | Value |',
        '|---|---:|---:|',
    ]
    for row in sorted(metrics, key=lambda r: r['destination']):
        lines.append(f'| `{row["destination"]}` | {row["metric_name"]} | {row["metric_value"]} |')
    (curated / 'results_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Curate confirmed VLLM results and quarantine other outputs.')
    parser.add_argument('--outputs', default=str(DEFAULT_OUTPUTS))
    parser.add_argument('--curated', default=str(DEFAULT_CURATED))
    parser.add_argument('--quarantine-root', default=str(DEFAULT_QUARANTINE))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--allow-active', action='store_true')
    args = parser.parse_args()

    outputs = Path(args.outputs).resolve()
    curated = Path(args.curated).resolve()
    quarantine = Path(args.quarantine_root).resolve() / utc_stamp()

    if not outputs.exists():
        raise SystemExit(f'outputs directory not found: {outputs}')

    jobs = active_jobs()
    if jobs and not args.allow_active:
        print('Active evaluation jobs detected; refusing to move/copy results until they finish.')
        for pid, cmd in jobs:
            print(f'  {pid}: {cmd}')
        print('Re-run with --dry-run to inspect, or wait for jobs to finish.')
        raise SystemExit(2)

    manifest_rows = []
    quarantine_rows = []
    keep_paths = []

    for name in KEEP_ROOTS:
        path = outputs / name
        if not path.exists():
            continue
        has_vllm, cfg = has_vllm_config(path)
        if 'vllm' in name or has_vllm:
            keep_paths.append(path)
            print(f'keep: {rel(path)}' + (f' evidence={rel(cfg)}' if cfg else ''))
        else:
            print(f'skip keep root without VLLM evidence: {rel(path)}')

    for name in KEEP_SUBTREES:
        path = outputs / name
        if path.exists():
            keep_paths.append(path)
            print(f'keep derived: {rel(path)}')

    for path in keep_paths:
        manifest_rows.extend(copy_tree(path, curated, outputs, args.dry_run))

    for name in QUARANTINE_SUBTREES:
        path = outputs / name
        quarantine_rows.extend(move_tree(path, quarantine, outputs, args.dry_run, 'not_vllm_derived_or_not_confirmed'))

    for name in QUARANTINE_ROOTS:
        path = outputs / name
        quarantine_rows.extend(move_tree(path, quarantine, outputs, args.dry_run, 'non_vllm_or_stale_output_root'))

    fields = ['action', 'source', 'destination', 'reason', 'bytes', 'metric_name', 'metric_value']
    if not args.dry_run:
        write_csv(curated / 'manifest.csv', manifest_rows, fields)
        write_csv(curated / 'quarantine_manifest.csv', quarantine_rows, fields)
        render_summary(curated, manifest_rows)
    else:
        dry_root = REPO_ROOT / 'outputs_vllm_curated_dry_run'
        write_csv(dry_root / 'manifest.csv', manifest_rows, fields)
        write_csv(dry_root / 'quarantine_manifest.csv', quarantine_rows, fields)
        render_summary(dry_root, manifest_rows)

    print(f'kept files: {len(manifest_rows)}')
    print(f'quarantined files: {len(quarantine_rows)}')
    if args.dry_run:
        print(f'dry-run manifests: {rel(REPO_ROOT / "outputs_vllm_curated_dry_run")}')
    else:
        print(f'curated root: {rel(curated)}')
        print(f'quarantine root: {rel(quarantine)}')


if __name__ == '__main__':
    main()
