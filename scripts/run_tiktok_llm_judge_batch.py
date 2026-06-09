#!/usr/bin/env python3
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KEY_CONF = '/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/config/key.conf'
DEFAULT_JUDGE_MODEL = 'gpt-5.4-mini-2026-03-17'


def split_list(value):
    return [item.strip() for item in (value or '').split(',') if item.strip()]


def parse_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_name(value):
    value = value.rstrip('/').split('/')[-1] or 'model'
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value)


def shell_join(cmd):
    return ' '.join(shlex.quote(str(part)) for part in cmd)


def load_key_conf(path, env):
    conf_path = Path(path)
    if not conf_path.exists():
        print(f'[warn] key conf not found: {conf_path}', file=sys.stderr)
        return
    for raw_line in conf_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in env:
            env[key] = value


def detect_gpus():
    visible = split_list(os.environ.get('CUDA_VISIBLE_DEVICES'))
    if visible:
        return visible
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--list-gpus'],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [str(i) for i, line in enumerate(output.splitlines()) if line.strip()]
    except Exception:
        return []


@dataclass
class Job:
    kind: str
    model_name: str
    gpu_id: str | None
    cmd: list[str]
    log_file: Path
    process: subprocess.Popen | None = None
    returncode: int | None = None


def build_config(model_name, model_path, datasets, output_dir):
    model_class = os.environ.get('MODEL_CLASS', 'Qwen2VLChat')
    model_kwargs = {
        'min_pixels': 1280 * 28 * 28,
        'max_pixels': 16384 * 28 * 28,
        'use_custom_prompt': False,
    }
    if os.environ.get('MODEL_KWARGS_JSON'):
        model_kwargs.update(json.loads(os.environ['MODEL_KWARGS_JSON']))

    cfg = {
        'model': {
            model_name: {
                'class': model_class,
                'model_path': model_path,
                **model_kwargs,
            }
        }
    }
    cfg_dir = output_dir / 'configs'
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / f'{model_name}.json'
    cfg_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    return cfg_file


def base_run_cmd(config_file, datasets, work_dir, mode):
    cmd = [
        sys.executable,
        str(REPO_ROOT / 'run.py'),
        '--config',
        str(config_file),
        '--data',
        *datasets,
        '--work-dir',
        str(work_dir),
        '--mode',
        mode,
        '--reuse',
        '--api-nproc',
        os.environ.get('API_NPROC', '32'),
        '--retry',
        os.environ.get('RETRY', '6'),
    ]
    if os.environ.get('VERBOSE', '0') == '1':
        cmd.append('--verbose')
    if os.environ.get('KEEP_FAILED', '0') == '1':
        cmd.append('--keep-failed')
    extra = os.environ.get('RUN_EXTRA_ARGS', '').strip()
    if extra:
        cmd.extend(shlex.split(extra))
    return cmd


def eval_cmd(config_file, datasets, work_dir):
    cmd = base_run_cmd(config_file, datasets, work_dir, 'eval')
    cmd.extend([
        '--judge',
        os.environ.get('TIKTOK_JUDGE_MODEL', DEFAULT_JUDGE_MODEL),
        '--judge-args',
        os.environ.get('JUDGE_ARGS_JSON', '{"provider":"tiktok_azure"}'),
        '--judge-api-nproc',
        os.environ.get('JUDGE_API_NPROC', os.environ.get('API_NPROC', '32')),
        '--judge-retry',
        os.environ.get('JUDGE_RETRY', os.environ.get('RETRY', '6')),
        '--judge-timeout',
        os.environ.get('JUDGE_TIMEOUT', '600'),
    ])
    return cmd


def launch(job, base_env):
    env = base_env.copy()
    env['PYTHONPATH'] = f'{REPO_ROOT}:{env.get("PYTHONPATH", "")}'
    env.pop('RANK', None)
    env.pop('LOCAL_RANK', None)
    env.pop('WORLD_SIZE', None)
    env.pop('LOCAL_WORLD_SIZE', None)
    if job.kind == 'infer':
        env['CUDA_VISIBLE_DEVICES'] = job.gpu_id or ''
    else:
        env['CUDA_VISIBLE_DEVICES'] = ''

    job.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = job.log_file.open('w', encoding='utf-8')
    print(f'[{job.kind}] start {job.model_name} gpu={job.gpu_id or "-"}')
    print(f'[{job.kind}] log: {job.log_file}')
    print(f'[{job.kind}] cmd: {shell_join(job.cmd)}')
    job.process = subprocess.Popen(
        job.cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    job.process._vlmeval_log_handle = log_handle


def close_job(job):
    if job.process is not None and hasattr(job.process, '_vlmeval_log_handle'):
        job.process._vlmeval_log_handle.close()


def main():
    model_paths = split_list(os.environ.get('MODEL_PATHS'))
    datasets = split_list(os.environ.get('DATASETS'))
    if not model_paths:
        raise SystemExit('MODEL_PATHS is required, comma-separated.')
    if not datasets:
        raise SystemExit('DATASETS is required, comma-separated.')

    model_names = split_list(os.environ.get('MODEL_NAMES'))
    if model_names and len(model_names) != len(model_paths):
        raise SystemExit('MODEL_NAMES length must match MODEL_PATHS length.')
    if not model_names:
        model_names = [safe_name(path) for path in model_paths]

    gpus = split_list(os.environ.get('GPU_IDS')) or detect_gpus()
    if not gpus:
        gpus = ['']

    work_dir = Path(os.environ.get('WORK_DIR', REPO_ROOT / 'outputs' / 'tiktok_llm_judge_batch')).resolve()
    logs_dir = work_dir / 'batch_logs'
    max_eval_jobs = parse_int(os.environ.get('MAX_EVAL_JOBS'), min(len(gpus), 4))
    max_eval_jobs = max(1, max_eval_jobs)
    poll_interval = parse_int(os.environ.get('POLL_INTERVAL'), 5)
    dry_run = os.environ.get('DRY_RUN', '0') == '1'

    base_env = os.environ.copy()
    key_conf = base_env.get('KEY_CONF', DEFAULT_KEY_CONF)
    base_env['KEY_CONF'] = key_conf
    load_key_conf(key_conf, base_env)

    configs = {}
    for model_name, model_path in zip(model_names, model_paths):
        configs[model_name] = build_config(model_name, model_path, datasets, work_dir)

    infer_queue = []
    eval_queue = []
    for model_name in model_names:
        cfg = configs[model_name]
        infer_queue.append(Job(
            kind='infer',
            model_name=model_name,
            gpu_id=None,
            cmd=base_run_cmd(cfg, datasets, work_dir, 'infer'),
            log_file=logs_dir / f'{model_name}.infer.log',
        ))
        eval_queue.append(Job(
            kind='eval',
            model_name=model_name,
            gpu_id=None,
            cmd=eval_cmd(cfg, datasets, work_dir),
            log_file=logs_dir / f'{model_name}.eval.log',
        ))
    eval_by_model = {job.model_name: job for job in eval_queue}

    if dry_run:
        print(f'work_dir={work_dir}')
        print(f'gpus={gpus}')
        print(f'max_eval_jobs={max_eval_jobs}')
        for job in infer_queue:
            print(f'[dry-run infer] {job.model_name}: {shell_join(job.cmd)}')
        for job in eval_queue:
            print(f'[dry-run eval] {job.model_name}: CUDA_VISIBLE_DEVICES="" {shell_join(job.cmd)}')
        return

    available_gpus = list(gpus)
    running_infer = []
    running_eval = []
    completed = []
    failed = []
    ready_eval = []

    while infer_queue or running_infer or ready_eval or running_eval:
        while infer_queue and available_gpus:
            gpu_id = available_gpus.pop(0)
            job = infer_queue.pop(0)
            job.gpu_id = gpu_id
            launch(job, base_env)
            running_infer.append(job)

        for job in list(running_infer):
            ret = job.process.poll()
            if ret is None:
                continue
            job.returncode = ret
            close_job(job)
            running_infer.remove(job)
            available_gpus.append(job.gpu_id)
            if ret == 0:
                print(f'[infer] done {job.model_name}')
                ready_eval.append(eval_by_model[job.model_name])
                completed.append(job)
            else:
                print(f'[infer] failed {job.model_name}, rc={ret}, log={job.log_file}', file=sys.stderr)
                failed.append(job)

        while ready_eval and len(running_eval) < max_eval_jobs:
            job = ready_eval.pop(0)
            launch(job, base_env)
            running_eval.append(job)

        for job in list(running_eval):
            ret = job.process.poll()
            if ret is None:
                continue
            job.returncode = ret
            close_job(job)
            running_eval.remove(job)
            if ret == 0:
                print(f'[eval] done {job.model_name}')
                completed.append(job)
            else:
                print(f'[eval] failed {job.model_name}, rc={ret}, log={job.log_file}', file=sys.stderr)
                failed.append(job)

        if infer_queue or running_infer or ready_eval or running_eval:
            time.sleep(poll_interval)

    print('\nBatch summary')
    print(f'  completed jobs: {len(completed)}')
    print(f'  failed jobs:    {len(failed)}')
    for job in failed:
        print(f'  failed: {job.kind} {job.model_name} rc={job.returncode} log={job.log_file}')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
