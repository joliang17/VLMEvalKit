#!/usr/bin/env python3
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OPSD_ROOT = REPO_ROOT.parent
PROJECT_ROOT = OPSD_ROOT.parent
CACHE_ROOT = PROJECT_ROOT / "cache"
CURATED = REPO_ROOT / "outputs_vllm_curated"
BY_MODEL = CURATED / "by_model"
DEFAULT_WORK_DIR = CURATED / "qwen3vl4b_ckpt152like_qgen_vllm_4gpu_matrix"
DEFAULT_BASE_MODEL = (
    CACHE_ROOT
    / "transformers/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"
)
DEFAULT_KEY_CONF = OPSD_ROOT / "config/key.conf"
DEFAULT_MERGE_SCRIPT = OPSD_ROOT / "unsup-opsd/eval/merge.py"
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini-2026-03-17"
DATASETS = [
    "BLINK",
    "MMStar",
    "MMBench_DEV_EN",
    "VStarBench",
    "MathVista_MINI",
    "LogicVista",
    "CV-Bench-2D",
    "CV-Bench-3D",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    ckpt: Path
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def merged(self) -> Path:
        return self.ckpt.with_name(self.ckpt.name + "-merged")


@dataclass
class Task:
    model: ModelSpec
    dataset: str
    prediction: Path | None
    score: Path | None
    needs_infer: bool
    needs_eval: bool


@dataclass
class Job:
    kind: str
    model: ModelSpec
    datasets: list[str]
    cmd: list[str]
    log_file: Path
    gpu_id: str | None = None
    process: subprocess.Popen | None = None
    returncode: int | None = None


def split_list(value: str | None, default: list[str]) -> list[str]:
    if value is None or not value.strip():
        return default
    return [item.strip() for item in value.replace(",", " ").split() if item.strip()]


def parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def shell_join(cmd: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def model_specs() -> list[ModelSpec]:
    custom_ckpts = split_list(os.environ.get("CUSTOM_CKPT_PATHS"), [])
    if custom_ckpts:
        custom_names = split_list(os.environ.get("CUSTOM_MODEL_NAMES"), [])
        if custom_names and len(custom_names) != len(custom_ckpts):
            raise SystemExit(
                "CUSTOM_MODEL_NAMES must have the same number of entries as CUSTOM_CKPT_PATHS"
            )
        specs = []
        for index, custom_ckpt in enumerate(custom_ckpts):
            ckpt = Path(custom_ckpt)
            if custom_names:
                model_name = custom_names[index]
            else:
                model_name = ckpt.name.replace("checkpoint-", "ckpt")
            specs.append(ModelSpec(name=model_name, ckpt=ckpt))
        return specs

    custom_ckpt = os.environ.get("CUSTOM_CKPT_PATH")
    if custom_ckpt:
        aliases = tuple(split_list(os.environ.get("CUSTOM_MODEL_ALIAS"), []))
        model_name = os.environ.get("CUSTOM_MODEL_NAME")
        if not model_name:
            model_name = Path(custom_ckpt).name.replace("checkpoint-", "ckpt")
        return [ModelSpec(name=model_name, ckpt=Path(custom_ckpt), aliases=aliases)]

    normal_root = Path(
        os.environ.get(
            "CKPT152LIKE_ROOT",
            OPSD_ROOT
            / "unsup-opsd-vllm-vlm/work_dirs/opsd_vlm/"
            "qwen3vl4b_normal_vllm_4gpu_ckpt152like/"
            "Qwen3-VL-4B-Instruct-normal-vllm-4gpu-ckpt152like",
        )
    )
    qgen_root = Path(
        os.environ.get(
            "QGEN_ROOT",
            OPSD_ROOT
            / "qgen_opsd/work_dirs/qgen_opsd_vlm/qwen3vl4b_qgen_mix_virl39k/"
            "qwen3vl4b_qgen_mix_virl39k_no_thinking",
        )
    )
    specs: list[ModelSpec] = []
    for step in (200, 400, 606):
        specs.append(
            ModelSpec(
                name=f"qwen3vl4b_trained_ckpt152like_4gpu_ckpt{step}",
                ckpt=normal_root / f"checkpoint-{step}",
                aliases=(f"qwen3vl4b_normal_vllm_ckpt{step}",),
            )
        )
    for step in (500, 1000, 1500, 2000):
        specs.append(
            ModelSpec(
                name=f"qwen3vl4b_qgen_mix_virl39k_ckpt{step}",
                ckpt=qgen_root / f"checkpoint-{step}",
                aliases=(f"qwen3vl4b_qgen_vllm_ckpt{step}",),
            )
        )
    requested = split_list(os.environ.get("MODEL_FILTER"), [])
    if requested:
        allowed = set(requested)
        specs = [
            spec
            for spec in specs
            if spec.name in allowed or spec.ckpt.name.replace("checkpoint-", "ckpt") in allowed
        ]
    return specs


def all_stems(spec: ModelSpec) -> list[str]:
    return [spec.name, *spec.aliases]


def is_score_dataset(dataset: str) -> bool:
    return dataset in {"MathVista_MINI", "LogicVista"}


def score_patterns(dataset: str) -> list[str]:
    return ["*_score.csv"] if is_score_dataset(dataset) else ["*_acc.csv"]


def find_prediction(spec: ModelSpec, dataset: str, work_dir: Path) -> Path | None:
    roots: list[tuple[Path, str]] = []
    for stem in all_stems(spec):
        roots.append((BY_MODEL / stem / "results", stem))
        roots.append((work_dir / stem, stem))
        roots.append((work_dir / spec.name, stem))
    for root, stem in roots:
        if not root.exists():
            continue
        matches = sorted(
            list(root.glob(f"**/{stem}_{dataset}.xlsx")) + list(root.glob(f"**/{stem}_{dataset}.pkl")),
            key=lambda p: -p.stat().st_mtime,
        )
        if matches:
            return matches[0]
    return None


def find_score(spec: ModelSpec, dataset: str, work_dir: Path) -> Path | None:
    roots: list[tuple[Path, str]] = []
    for stem in all_stems(spec):
        roots.append((BY_MODEL / stem / "scoring", stem))
        roots.append((work_dir / stem, stem))
        roots.append((work_dir / spec.name, stem))
    for root, stem in roots:
        if not root.exists():
            continue
        for pattern in score_patterns(dataset):
            matches = [
                p
                for p in root.glob(f"**/{pattern}")
                if dataset in p.name and stem in str(p) and "_llm_only" not in p.name
            ]
            matches = sorted(matches, key=lambda p: -p.stat().st_mtime)
            if matches:
                return matches[0]
    return None


def load_key_conf(path: Path, env: dict[str, str]) -> None:
    if not path.exists():
        print(f"[warn] key conf not found: {path}", file=sys.stderr, flush=True)
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in env:
            env[key] = value


def build_config(spec: ModelSpec, work_dir: Path, dry_run: bool) -> Path:
    cfg_dir = work_dir / "configs"
    cfg_file = cfg_dir / f"{spec.name}.json"
    cfg = {
        "model": {
            spec.name: {
                "class": "Qwen3VLChat",
                "model_path": str(spec.merged),
                "min_pixels": 1280 * 28 * 28,
                "max_pixels": 16384 * 28 * 28,
                "use_custom_prompt": False,
                "use_vllm": True,
                "temperature": 0.7,
                "max_new_tokens": 16384,
                "repetition_penalty": 1.0,
                "presence_penalty": 1.5,
                "top_p": 0.8,
                "top_k": 20,
            }
        }
    }
    if os.environ.get("MODEL_KWARGS_JSON"):
        cfg["model"][spec.name].update(json.loads(os.environ["MODEL_KWARGS_JSON"]))
    if not dry_run:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_file


def stage_prediction(spec: ModelSpec, dataset: str, prediction: Path, work_dir: Path, dry_run: bool) -> Path:
    run_dir = work_dir / spec.name / "T19700101-000000"
    staged = run_dir / f"{spec.name}_{dataset}{prediction.suffix}"
    if dry_run:
        return staged
    run_dir.mkdir(parents=True, exist_ok=True)
    if staged.exists() and staged.stat().st_size == prediction.stat().st_size:
        return staged
    shutil.copy2(prediction, staged)
    return staged


def base_run_cmd(cfg: Path, datasets: list[str], work_dir: Path, mode: str) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "run.py"),
        "--config",
        str(cfg),
        "--data",
        *datasets,
        "--work-dir",
        str(work_dir),
        "--mode",
        mode,
        "--reuse",
        "--api-nproc",
        os.environ.get("API_NPROC", "32"),
        "--retry",
        os.environ.get("RETRY", "6"),
    ]
    extra = os.environ.get("RUN_EXTRA_ARGS", "").strip()
    if extra:
        cmd.extend(shlex.split(extra))
    return cmd


def judge_args_json() -> str:
    raw = os.environ.get("JUDGE_ARGS_JSON", '{"provider":"tiktok_azure"}')
    try:
        return json.dumps(json.loads(raw), separators=(",", ":"))
    except json.JSONDecodeError:
        mangled = raw.strip()
        if mangled.startswith("{") and mangled.endswith("}") and ":" in mangled:
            body = mangled[1:-1].strip()
            if "," not in body:
                key, value = body.split(":", 1)
                candidate = json.dumps(
                    {key.strip().strip("\"'"): value.strip().strip("\"'")},
                    separators=(",", ":"),
                )
                print(f"[warn] repaired invalid JUDGE_ARGS_JSON={raw!r} -> {candidate!r}", flush=True)
                return candidate
        fixed = raw
        while fixed.endswith("}"):
            fixed = fixed[:-1]
            candidate = fixed + "}"
            try:
                normalized = json.dumps(json.loads(candidate), separators=(",", ":"))
                print(f"[warn] sanitized invalid JUDGE_ARGS_JSON={raw!r} -> {normalized!r}", flush=True)
                return normalized
            except json.JSONDecodeError:
                continue
        raise


def eval_cmd(cfg: Path, datasets: list[str], work_dir: Path) -> list[str]:
    cmd = base_run_cmd(cfg, datasets, work_dir, "eval")
    cmd.extend(
        [
            "--judge",
            os.environ.get("TIKTOK_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
            "--judge-args",
            judge_args_json(),
            "--judge-api-nproc",
            os.environ.get("JUDGE_API_NPROC", os.environ.get("API_NPROC", "32")),
            "--judge-retry",
            os.environ.get("JUDGE_RETRY", os.environ.get("RETRY", "6")),
            "--judge-timeout",
            os.environ.get("JUDGE_TIMEOUT", "600"),
        ]
    )
    return cmd


def discover_tasks(specs: list[ModelSpec], datasets: list[str], work_dir: Path) -> list[Task]:
    tasks: list[Task] = []
    for spec in specs:
        for dataset in datasets:
            score = find_score(spec, dataset, work_dir)
            prediction = find_prediction(spec, dataset, work_dir)
            needs_eval = score is None
            needs_infer = needs_eval and prediction is None
            tasks.append(
                Task(
                    model=spec,
                    dataset=dataset,
                    prediction=prediction,
                    score=score,
                    needs_infer=needs_infer,
                    needs_eval=needs_eval,
                )
            )
    return tasks


def ensure_checkpoints(specs: list[ModelSpec], tasks: list[Task], dry_run: bool) -> None:
    base_model = Path(os.environ.get("BASE_MODEL_PATH", DEFAULT_BASE_MODEL))
    merge_script = Path(os.environ.get("MERGE_SCRIPT", DEFAULT_MERGE_SCRIPT))
    needs_model = {task.model.name for task in tasks if task.needs_infer}
    if not needs_model:
        print("[merge] no missing inference tasks; checkpoint merge is not needed", flush=True)
        return
    if not base_model.joinpath("config.json").exists():
        raise SystemExit(f"Base model config missing: {base_model}")
    if not merge_script.exists():
        raise SystemExit(f"Merge script missing: {merge_script}")
    for spec in specs:
        if spec.name not in needs_model:
            continue
        if spec.merged.joinpath("config.json").exists():
            print(f"[merge] using existing merged checkpoint: {spec.merged}", flush=True)
            continue
        if not spec.ckpt.joinpath("adapter_config.json").exists():
            raise SystemExit(f"Missing LoRA adapter checkpoint: {spec.ckpt}")
        cmd = [
            sys.executable,
            str(merge_script),
            "--lora_path",
            str(spec.ckpt),
            "--base_model",
            str(base_model),
            "--output_path",
            str(spec.merged),
            "--dtype",
            os.environ.get("MERGE_DTYPE", "bfloat16"),
            "--device_map",
            os.environ.get("MERGE_DEVICE_MAP", "auto"),
        ]
        print(f"[merge] {shell_join(cmd)}", flush=True)
        if not dry_run:
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        if not dry_run and not spec.merged.joinpath("config.json").exists():
            raise SystemExit(f"Merged checkpoint still missing config.json: {spec.merged}")


def process_lines() -> list[tuple[int, str]]:
    out = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True)
    rows = []
    for line in out.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid_text, cmd = stripped.split(None, 1)
        rows.append((int(pid_text), cmd))
    return rows


def stop_existing(dry_run: bool) -> None:
    if not parse_bool(os.environ.get("STOP_EXISTING"), True):
        print("[stop] STOP_EXISTING=0; leaving current processes alone", flush=True)
        return
    self_pid = os.getpid()
    protected_pids = {self_pid}
    parent_pid = os.getppid()
    while parent_pid and parent_pid not in protected_pids:
        protected_pids.add(parent_pid)
        try:
            with open(f"/proc/{parent_pid}/stat", "r", encoding="utf-8") as f:
                stat = f.read().split()
            parent_pid = int(stat[3])
        except Exception:
            break
    patterns = [
        "qwen3vl4b_qgen_mix_virl39k",
        "qwen3vl4b_qgen_vllm_ckpt",
        "qwen3vl4b_normal_vllm_ckpt",
        "qwen3vl4b_trained_ckpt152like_4gpu",
        "normal_qgen_ckpts_blink_mmstar_vllm_gpu4_7",
        "qgen_eval_300_500_1000_logic_train075",
        "qwen3vl4b_ckpt152like_qgen_vllm_4gpu_matrix",
    ]
    skip_patterns = [
        "run_qwen3vl4b_vllm_eval_matrix.py",
        "ps -eo",
        "rg ",
    ]
    targets = []
    for pid, cmd in process_lines():
        if pid in protected_pids:
            continue
        if any(skip in cmd for skip in skip_patterns):
            continue
        if str(REPO_ROOT) not in cmd and "VLMEvalKit" not in cmd:
            continue
        if any(pattern in cmd for pattern in patterns):
            targets.append((pid, cmd))
    if not targets:
        print("[stop] no overlapping target evaluation processes detected", flush=True)
        return
    print("[stop] target processes:", flush=True)
    for pid, cmd in targets:
        print(f"  pid={pid} {cmd}", flush=True)
    if dry_run:
        return
    for pid, _cmd in sorted(targets, reverse=True):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(5)
    for pid, _cmd in sorted(targets, reverse=True):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch(job: Job, base_env: dict[str, str]) -> None:
    env = base_env.copy()
    pythonpath_entries = [str(REPO_ROOT)]
    if parse_bool(env.get("ALLOW_TRUNCATED_IMAGES"), False):
        pythonpath_entries.append(str(REPO_ROOT / "tools/pil_truncated_image_sitecustomize"))
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_entries)
    env.pop("RANK", None)
    env.pop("LOCAL_RANK", None)
    env.pop("WORLD_SIZE", None)
    env.pop("LOCAL_WORLD_SIZE", None)
    if job.kind == "infer":
        env["CUDA_VISIBLE_DEVICES"] = job.gpu_id or ""
        cache_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{job.model.name}_{'_'.join(job.datasets)}_gpu{job.gpu_id or 'none'}")
        compile_cache = Path(env.get("VLLM_COMPILE_CACHE_ROOT", CACHE_ROOT / "vllm_eval_compile_cache")) / cache_tag
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(compile_cache / "torchinductor"))
        env.setdefault("TRITON_CACHE_DIR", str(compile_cache / "triton"))
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    job.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = job.log_file.open("w", encoding="utf-8")
    print(
        f"[{job.kind}] start {job.model.name} datasets={','.join(job.datasets)} "
        f"gpu={job.gpu_id or '-'} log={job.log_file}",
        flush=True,
    )
    print(f"[{job.kind}] cmd: {shell_join(job.cmd)}", flush=True)
    job.process = subprocess.Popen(
        job.cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    job.process._vlmeval_log_handle = log_handle


def close_job(job: Job) -> None:
    if job.process is not None and hasattr(job.process, "_vlmeval_log_handle"):
        job.process._vlmeval_log_handle.close()


def run_jobs(infer_jobs: list[Job], eval_jobs: list[Job], gpus: list[str], base_env: dict[str, str]) -> int:
    max_eval_jobs = max(1, parse_int(os.environ.get("MAX_EVAL_JOBS"), min(len(gpus), 4)))
    poll_interval = max(1, parse_int(os.environ.get("POLL_INTERVAL"), 5))
    infer_queue = infer_jobs[:]
    pending_infer_by_model: dict[str, int] = {}
    for job in infer_jobs:
        pending_infer_by_model[job.model.name] = pending_infer_by_model.get(job.model.name, 0) + 1
    eval_waiting_by_model = {job.model.name: job for job in eval_jobs}
    ready_eval = [job for job in eval_jobs if pending_infer_by_model.get(job.model.name, 0) == 0]
    running_infer: list[Job] = []
    running_eval: list[Job] = []
    available_gpus = gpus[:]
    failed: list[Job] = []
    completed: list[Job] = []

    while infer_queue or running_infer or ready_eval or running_eval:
        while infer_queue and available_gpus:
            job = infer_queue.pop(0)
            job.gpu_id = available_gpus.pop(0)
            launch(job, base_env)
            running_infer.append(job)
        for job in list(running_infer):
            ret = job.process.poll()
            if ret is None:
                continue
            job.returncode = ret
            close_job(job)
            running_infer.remove(job)
            available_gpus.append(job.gpu_id or "")
            if ret == 0:
                print(f"[infer] done {job.model.name}", flush=True)
                completed.append(job)
                pending_infer_by_model[job.model.name] = pending_infer_by_model.get(job.model.name, 1) - 1
                eval_job = eval_waiting_by_model.get(job.model.name)
                if (
                    eval_job is not None
                    and eval_job not in ready_eval
                    and pending_infer_by_model.get(job.model.name, 0) == 0
                ):
                    ready_eval.append(eval_job)
            else:
                print(f"[infer] failed {job.model.name} rc={ret} log={job.log_file}", file=sys.stderr, flush=True)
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
                print(f"[eval] done {job.model.name}", flush=True)
                completed.append(job)
            else:
                print(f"[eval] failed {job.model.name} rc={ret} log={job.log_file}", file=sys.stderr, flush=True)
                failed.append(job)
        if infer_queue or running_infer or ready_eval or running_eval:
            time.sleep(poll_interval)
    print(f"[summary] completed_jobs={len(completed)} failed_jobs={len(failed)}", flush=True)
    return 1 if failed else 0


def print_plan(tasks: list[Task], work_dir: Path) -> None:
    print("Evaluation matrix", flush=True)
    print(f"  work dir: {work_dir}", flush=True)
    for task in tasks:
        if task.score:
            state = f"skip score={task.score}"
        elif task.prediction:
            state = f"eval-only prediction={task.prediction}"
        else:
            state = "infer+eval"
        print(f"  {task.model.name} x {task.dataset}: {state}", flush=True)


def main() -> int:
    dry_run = parse_bool(os.environ.get("DRY_RUN"), False)
    work_dir = Path(os.environ.get("WORK_DIR", DEFAULT_WORK_DIR)).resolve()
    datasets = split_list(os.environ.get("DATASETS"), DATASETS)
    gpus = split_list(os.environ.get("GPU_IDS"), ["0", "1", "2", "3"])
    if len(set(gpus)) != len(gpus):
        raise SystemExit(f"GPU_IDS contains duplicates: {','.join(gpus)}")

    stop_existing(dry_run)
    specs = model_specs()
    tasks = discover_tasks(specs, datasets, work_dir)
    print_plan(tasks, work_dir)
    ensure_checkpoints(specs, tasks, dry_run)

    if not dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)

    cfgs = {spec.name: build_config(spec, work_dir, dry_run) for spec in specs}
    by_model: dict[str, list[Task]] = {}
    for task in tasks:
        if task.needs_eval:
            by_model.setdefault(task.model.name, []).append(task)
            if task.prediction and not task.needs_infer:
                staged = stage_prediction(task.model, task.dataset, task.prediction, work_dir, dry_run)
                print(f"[reuse] stage {task.prediction} -> {staged}", flush=True)

    infer_jobs: list[Job] = []
    eval_jobs: list[Job] = []
    logs_dir = work_dir / "batch_logs"
    split_infer_by_dataset = parse_bool(os.environ.get("SPLIT_INFER_BY_DATASET"), False)
    for spec in specs:
        model_tasks = by_model.get(spec.name, [])
        infer_datasets = [task.dataset for task in model_tasks if task.needs_infer]
        eval_datasets = [task.dataset for task in model_tasks]
        if infer_datasets and split_infer_by_dataset:
            for dataset in infer_datasets:
                infer_jobs.append(
                    Job(
                        kind="infer",
                        model=spec,
                        datasets=[dataset],
                        cmd=base_run_cmd(cfgs[spec.name], [dataset], work_dir, "infer"),
                        log_file=logs_dir / f"{spec.name}.{dataset}.infer.log",
                    )
                )
        elif infer_datasets:
            infer_jobs.append(
                Job(
                    kind="infer",
                    model=spec,
                    datasets=infer_datasets,
                    cmd=base_run_cmd(cfgs[spec.name], infer_datasets, work_dir, "infer"),
                    log_file=logs_dir / f"{spec.name}.infer.log",
                )
            )
        if eval_datasets:
            eval_jobs.append(
                Job(
                    kind="eval",
                    model=spec,
                    datasets=eval_datasets,
                    cmd=eval_cmd(cfgs[spec.name], eval_datasets, work_dir),
                    log_file=logs_dir / f"{spec.name}.eval.log",
                )
            )

    print("Scheduler setup", flush=True)
    print(f"  GPUs: {','.join(gpus)}", flush=True)
    print(f"  infer jobs: {len(infer_jobs)}", flush=True)
    print(f"  eval jobs: {len(eval_jobs)}", flush=True)
    if dry_run:
        for index, job in enumerate(infer_jobs):
            print(f"[dry-run infer] gpu={gpus[index % len(gpus)]} {shell_join(job.cmd)}", flush=True)
        for job in eval_jobs:
            print(f"[dry-run eval] {shell_join(job.cmd)}", flush=True)
        return 0

    base_env = os.environ.copy()
    key_conf = Path(base_env.get("KEY_CONF", DEFAULT_KEY_CONF))
    base_env["KEY_CONF"] = str(key_conf)
    base_env.setdefault("LMUData", str(CACHE_ROOT / "simple-mmeval/datasets"))
    base_env.setdefault("HF_HOME", str(CACHE_ROOT))
    base_env.setdefault("HF_HUB_CACHE", str(CACHE_ROOT / "transformers"))
    base_env.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_ROOT / "transformers"))
    base_env.setdefault("TRANSFORMERS_CACHE", str(CACHE_ROOT / "transformers"))
    base_env.setdefault("HF_XET_CACHE", str(CACHE_ROOT / "xet"))
    base_env.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
    base_env.setdefault("VLMEVAL_REQUIRE_WORKING_JUDGE", "1")
    base_env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    base_env.pop("VLMEVAL_MCQ_LLM_ONLY", None)
    base_env.pop("VLMEVAL_MATHVISTA_LLM_ONLY", None)
    load_key_conf(key_conf, base_env)

    rc = run_jobs(infer_jobs, eval_jobs, gpus, base_env)
    print("[post] organizing curated outputs", flush=True)
    subprocess.run([sys.executable, "tools/organize_curated_by_model.py"], cwd=str(REPO_ROOT), check=False)
    print("[post] rendering experiment report", flush=True)
    subprocess.run([sys.executable, "tools/render_experiment_report.py"], cwd=str(REPO_ROOT), check=False)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(work_dir),
        "datasets": datasets,
        "models": [spec.name for spec in specs],
        "failed": rc != 0,
    }
    (work_dir / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
