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
DEFAULT_KEY_CONF = str((REPO_ROOT.parent / 'config' / 'key.conf').resolve())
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


def validate_gpu_pool(gpus):
    if not gpus:
        return ['']
    seen = set()
    duplicates = []
    for gpu in gpus:
        if gpu in seen:
            duplicates.append(gpu)
        seen.add(gpu)
    if duplicates:
        raise SystemExit(f'GPU_IDS contains duplicate entries: {",".join(duplicates)}')
    return gpus


def describe_infer_schedule(model_names, gpus):
    if gpus == ['']:
        return 'no explicit GPU binding'
    first_wave = [
        f'{model_name}->gpu{gpus[offset]}'
        for offset, model_name in enumerate(model_names[:len(gpus)])
    ]
    queued = model_names[len(gpus):]
    desc = 'first wave [' + ', '.join(first_wave) + ']'
    if queued:
        desc += ' queued [' + ', '.join(queued) + ']'
    return desc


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
    cuda_visible = env.get('CUDA_VISIBLE_DEVICES', '')
    print(f'[{job.kind}] start {job.model_name} gpu={job.gpu_id or "-"}', flush=True)
    print(f'[{job.kind}] CUDA_VISIBLE_DEVICES={cuda_visible!r}', flush=True)
    print(f'[{job.kind}] log: {job.log_file}', flush=True)
    print(f'[{job.kind}] cmd: {shell_join(job.cmd)}', flush=True)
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


def print_batch_setup(model_names, datasets, gpus, work_dir, logs_dir, max_eval_jobs):
    print('Batch scheduler setup', flush=True)
    print(f'  models:          {",".join(model_names)}', flush=True)
    print(f'  datasets:        {",".join(datasets)}', flush=True)
    print(f'  gpu pool:        {",".join(gpus) if gpus != [""] else "-"}', flush=True)
    print(f'  infer workers:   {len(gpus) if gpus != [""] else 1}', flush=True)
    print(f'  eval workers:    {max_eval_jobs}', flush=True)
    print(f'  work dir:        {work_dir}', flush=True)
    print(f'  logs dir:        {logs_dir}', flush=True)
    print(f'  infer schedule:  {describe_infer_schedule(model_names, gpus)}', flush=True)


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

    gpus = validate_gpu_pool(split_list(os.environ.get('GPU_IDS')) or detect_gpus())

    work_dir = Path(os.environ.get('WORK_DIR', REPO_ROOT / 'outputs_vllm_curated' / 'tiktok_llm_judge_batch')).resolve()
    logs_dir = work_dir / 'batch_logs'
    max_eval_jobs = parse_int(os.environ.get('MAX_EVAL_JOBS'), min(len(gpus), 4))
    max_eval_jobs = max(1, max_eval_jobs)
    poll_interval = parse_int(os.environ.get('POLL_INTERVAL'), 5)
    dry_run = os.environ.get('DRY_RUN', '0') == '1'

    base_env = os.environ.copy()
    key_conf = base_env.get('KEY_CONF', DEFAULT_KEY_CONF)
    base_env['KEY_CONF'] = key_conf
    base_env.setdefault('VLMEVAL_REQUIRE_WORKING_JUDGE', '1')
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

    print_batch_setup(model_names, datasets, gpus, work_dir, logs_dir, max_eval_jobs)

    if dry_run:
        available_gpus = list(gpus)
        for idx, job in enumerate(infer_queue):
            gpu_id = available_gpus.pop(0)
            available_gpus.append(gpu_id)
            if idx < len(gpus):
                cuda_visible = repr(gpu_id)
                wait_note = ''
            else:
                cuda_visible = '<next-free-gpu>'
                wait_note = ' after a GPU is freed'
            print(
                f'[dry-run infer] {job.model_name}: '
                f'CUDA_VISIBLE_DEVICES={cuda_visible}{wait_note} {shell_join(job.cmd)}',
                flush=True,
            )
        for job in eval_queue:
            print(f'[dry-run eval] {job.model_name}: CUDA_VISIBLE_DEVICES="" {shell_join(job.cmd)}', flush=True)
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
                print(f'[infer] done {job.model_name} gpu={job.gpu_id or "-"}', flush=True)
                ready_eval.append(eval_by_model[job.model_name])
                completed.append(job)
            else:
                print(
                    f'[infer] failed {job.model_name}, gpu={job.gpu_id or "-"}, rc={ret}, log={job.log_file}',
                    file=sys.stderr,
                    flush=True,
                )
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
                print(f'[eval] done {job.model_name}', flush=True)
                completed.append(job)
            else:
                print(f'[eval] failed {job.model_name}, rc={ret}, log={job.log_file}', file=sys.stderr, flush=True)
                failed.append(job)

        if infer_queue or running_infer or ready_eval or running_eval:
            time.sleep(poll_interval)

    print('\nBatch summary', flush=True)
    print(f'  completed jobs: {len(completed)}', flush=True)
    print(f'  failed jobs:    {len(failed)}', flush=True)
    for job in failed:
        print(f'  failed: {job.kind} {job.model_name} rc={job.returncode} log={job.log_file}', flush=True)
    if failed:
        raise SystemExit(1)
    subprocess.run([sys.executable, 'tools/organize_curated_by_model.py'], cwd=str(REPO_ROOT), check=False)
    subprocess.run([sys.executable, 'tools/render_experiment_report.py'], cwd=str(REPO_ROOT), check=False)


if __name__ == '__main__':
    main()
