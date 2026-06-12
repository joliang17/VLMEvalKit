#!/usr/bin/env python3
"""Submit and merge Azure OpenAI Batch jobs for LLM-only VLMEval judging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlmeval.dataset import build_dataset  # noqa: E402
from vlmeval.dataset.utils.mathvista import MathVista_acc, build_mathvista_gpt4_prompt  # noqa: E402
from vlmeval.dataset.utils.multiple_choice import (  # noqa: E402
    build_choices,
    build_prompt,
    build_prompt_blink,
    build_prompt_cn,
    build_prompt_LEGO,
    build_prompt_wemath,
    report_acc,
    report_acc_MMSci,
    report_acc_MMT,
    report_acc_MMVP,
)
from vlmeval.smp import cn_string, dump, get_intermediate_file_path, load  # noqa: E402
from vlmeval.smp.vlm import build_option_str  # noqa: E402
from vlmeval.utils import can_infer, can_infer_lego  # noqa: E402


DEFAULT_KEY_CONF = "/mnt/bn/algo-masp-nas-arnold2/yijunliang/project/opsd/config/key.conf"
DEFAULT_API_VERSION = "2024-02-01"
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini-2026-03-17"
DEFAULT_SYNC_ENDPOINT = "https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl"
DEFAULT_RUN_ROOT = REPO_ROOT / "outputs_vllm_curated" / "batch_judge_runs"
SUPPORTED_MATHVISTA = {"MathVista_MINI"}
AZURE_BATCH_URL = "/chat/completions"
FINAL_BATCH_STATES = {"completed", "failed", "cancelled", "expired"}


def load_key_conf(path: str | None = None, env: dict[str, str] | None = None) -> None:
    env = env if env is not None else os.environ
    conf_path = Path(path or env.get("KEY_CONF") or DEFAULT_KEY_CONF)
    if not conf_path.exists():
        return
    for raw_line in conf_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in env:
            env[key] = value


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "sha256": digest.hexdigest(),
    }


def experiment_key(
    dataset: str,
    prediction_file: Path,
    judge_model: str,
    batch_endpoint: str,
) -> str:
    payload = {
        "dataset": dataset,
        "prediction_file": file_fingerprint(prediction_file),
        "judge_model": judge_model,
        "batch_provider": "azure",
        "batch_endpoint": batch_endpoint.rstrip("/"),
        "mode": "llm_only_batch_v1",
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def run_dir_for(args: argparse.Namespace, batch_endpoint: str) -> Path:
    if args.run_dir:
        return Path(args.run_dir).resolve()
    pred = Path(args.prediction_file).resolve()
    key = experiment_key(args.dataset, pred, args.judge_model, batch_endpoint)
    return Path(args.run_root).resolve() / f"{safe_name(args.dataset)}_{safe_name(pred.stem)}_{key}"


def custom_id(dataset: str, index: Any) -> str:
    return f"{dataset}:{int(index)}"


def parse_custom_id(value: str) -> int:
    return int(value.rsplit(":", 1)[1])


def normalize_mcq_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["index"] = [int(x) for x in data["index"]]
    data = data.sort_values(by="index")
    data["prediction"] = [str(x) for x in data["prediction"]]
    for key in list(data.keys()):
        normalized = key.lower() if key not in list(string.ascii_uppercase) else key
        if normalized != key:
            data[normalized] = data.pop(key)
    return data


def mcq_prompt_for_item(item: pd.Series, dataset_name: str) -> str:
    choices = build_choices(item)
    option_str = build_option_str(choices)
    if dataset_name == "BLINK":
        return build_prompt_blink(item["question"], option_str, item["prediction"])
    if dataset_name == "WeMath":
        return build_prompt_wemath(item["question"], option_str, item["prediction"])
    if cn_string(item["question"]):
        return build_prompt_cn(item["question"], option_str, item["prediction"])
    if "LEGO" in dataset_name:
        return build_prompt_LEGO(item["question"], option_str, item["prediction"], item["question_type"])
    return build_prompt(item["question"], option_str, item["prediction"])


def request_record(
    cid: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float | None,
    endpoint_url: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    return {
        "custom_id": cid,
        "method": "POST",
        "url": endpoint_url,
        "body": body,
    }


def build_requests(
    dataset_name: str,
    prediction_file: Path,
    judge_model: str,
    max_tokens: int,
    temperature: float | None,
    endpoint_url: str | None = None,
) -> list[dict[str, Any]]:
    endpoint_url = endpoint_url or AZURE_BATCH_URL
    data = load(str(prediction_file))
    records = []
    if dataset_name in SUPPORTED_MATHVISTA:
        for _, item in data.iterrows():
            prompt = build_mathvista_gpt4_prompt(item)
            records.append(
                request_record(
                    custom_id(dataset_name, item["index"]),
                    judge_model,
                    prompt,
                    max_tokens,
                    temperature,
                    endpoint_url,
                )
            )
        return records

    data = normalize_mcq_data(data)
    for _, item in data.iterrows():
        prompt = mcq_prompt_for_item(item, dataset_name)
        records.append(request_record(custom_id(dataset_name, item["index"]), judge_model, prompt, max_tokens, temperature, endpoint_url))
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def response_text(line: dict[str, Any]) -> str:
    if line.get("error"):
        return ""
    body = ((line.get("response") or {}).get("body") or {})
    choices = body.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(part))
        return "".join(parts).strip()
    return str(content).strip()


def load_batch_answers(output_jsonl: Path) -> dict[int, dict[str, Any]]:
    answers: dict[int, dict[str, Any]] = {}
    for line in read_jsonl(output_jsonl):
        idx = parse_custom_id(line["custom_id"])
        answers[idx] = {"text": response_text(line), "raw": line}
    return answers


def output_eval_file(prediction_file: Path, output_dir: Path | None = None) -> Path:
    base_dir = output_dir or prediction_file.parent
    return base_dir / f"{prediction_file.stem}_llm_only{prediction_file.suffix}"


def result_name_str(judge_model: str) -> str:
    return {"chatgpt-0125": "openai", "gpt-4-0125": "gpt4"}.get(judge_model, judge_model)


def answer_map_for(dataset_name: str) -> dict[int, str]:
    dataset = build_dataset(dataset_name)
    return {int(i): str(a) for i, a in zip(dataset.data["index"], dataset.data["answer"])}


def parse_mcq_option(item: pd.Series, answer_text: str, dataset_name: str) -> str:
    choices = build_choices(item)
    if "LEGO" in dataset_name:
        ret = can_infer_lego(answer_text, item["question_type"], choices)
    else:
        ret = can_infer(answer_text, choices)
    return ret or "Z"


def is_circular_dataset(dataset_name: str) -> bool:
    text = dataset_name.lower()
    return any(part in text for part in ["mmbench", "ccbench", "circular", "mmcr"])


def merge_mcq(
    dataset_name: str,
    prediction_file: Path,
    output_jsonl: Path,
    judge_model: str,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    data = normalize_mcq_data(load(str(prediction_file)))
    answers = load_batch_answers(output_jsonl)
    answer_map = answer_map_for(dataset_name)
    data = data[data["index"].isin(answer_map)].copy()
    data["GT"] = [answer_map[int(idx)] for idx in data["index"]]

    result: dict[int, dict[str, Any]] = {}
    if is_circular_dataset(dataset_name):
        if "g_index" not in data:
            data["g_index"] = [int(x % 1e6) for x in data["index"]]
        data["g_index"] = [int(x) for x in data["g_index"]]
        data_main = data[data["index"] == data["g_index"]].copy()
        for _, main in data_main.iterrows():
            gid = int(main["g_index"])
            group = data[data["g_index"] == gid]
            log_parts = []
            hit = 1
            for pos, item in enumerate(group.itertuples(index=False)):
                row = pd.Series(item._asdict())
                idx = int(row["index"])
                ans = answers.get(idx, {"text": "", "raw": {}})
                opt = parse_mcq_option(row, ans["text"], dataset_name)
                if opt != row["GT"]:
                    hit = 0
                log_parts.append(
                    f"Rolling {pos}: Answer is {row['GT']}; Batch output is {ans['text']}; Parsed is {opt}."
                )
            result[gid] = {"hit": hit, "log": "\n".join(log_parts)}
        eval_data = data_main.copy()
        eval_data["hit"] = [result[int(i)]["hit"] for i in eval_data["index"]]
        eval_data["log"] = [result[int(i)]["log"] for i in eval_data["index"]]
    else:
        for _, item in data.iterrows():
            idx = int(item["index"])
            ans = answers.get(idx, {"text": "", "raw": {}})
            opt = parse_mcq_option(item, ans["text"], dataset_name)
            hit = int(opt == item["GT"])
            result[idx] = {"hit": hit, "log": f"Batch output: {ans['text']}; Parsed: {opt}."}
        eval_data = data.copy()
        eval_data["hit"] = [result[int(i)]["hit"] for i in eval_data["index"]]
        eval_data["log"] = [result[int(i)]["log"] for i in eval_data["index"]]

    if "GT" in eval_data:
        eval_data.pop("GT")

    eval_file = output_eval_file(prediction_file, output_dir)
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    dump(eval_data, str(eval_file))

    name = result_name_str(judge_model)
    pkl_file = Path(get_intermediate_file_path(str(eval_file), f"_{name}_result", "pkl"))
    record_file = Path(get_intermediate_file_path(str(eval_file), f"_{name}_result"))
    dump(result, str(pkl_file))
    dump(eval_data, str(record_file))

    if "MMT" in dataset_name:
        acc = report_acc_MMT(eval_data)
    elif "MMSci" in dataset_name:
        acc = report_acc_MMSci(eval_data)
    elif dataset_name == "MMVP":
        acc = report_acc_MMVP(eval_data)
    else:
        acc = report_acc(eval_data)
    acc_file = Path(get_intermediate_file_path(str(eval_file), "_acc", "csv"))
    dump(acc, str(acc_file))
    return {"eval_file": eval_file, "pkl_file": pkl_file, "record_file": record_file, "score_file": acc_file}


def merge_mathvista(
    prediction_file: Path,
    output_jsonl: Path,
    judge_model: str,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    data = load(str(prediction_file)).copy()
    answers = load_batch_answers(output_jsonl)
    ans = {}
    logs = []
    results = []
    for _, item in data.iterrows():
        idx = int(item["index"])
        text = answers.get(idx, {"text": ""})["text"]
        log = "Succeed" if text else "Batch response missing or empty."
        ans[idx] = {"log": log, "res": text}
        logs.append(log)
        results.append(text)
    data["res"] = results
    data["log"] = logs

    eval_file = output_eval_file(prediction_file, output_dir)
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    dump(data.drop(columns=["res", "log"], errors="ignore"), str(eval_file))

    storage = Path(get_intermediate_file_path(str(eval_file), f"_{judge_model}"))
    tmp_file = Path(get_intermediate_file_path(str(eval_file), f"_{judge_model}", "pkl"))
    dump(ans, str(tmp_file))
    dump(data, str(storage))
    score = MathVista_acc(str(storage))
    score_file = Path(get_intermediate_file_path(str(storage), "_score", "csv"))
    dump(score, str(score_file))
    return {"eval_file": eval_file, "pkl_file": tmp_file, "record_file": storage, "score_file": score_file}


def merge_outputs(args: argparse.Namespace, run_dir: Path) -> dict[str, Path]:
    output_jsonl = Path(args.output_jsonl).resolve() if args.output_jsonl else run_dir / "output.jsonl"
    if not output_jsonl.exists():
        raise SystemExit(f"missing batch output jsonl: {output_jsonl}")
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    pred = Path(args.prediction_file).resolve()
    if args.dataset in SUPPORTED_MATHVISTA:
        paths = merge_mathvista(pred, output_jsonl, args.judge_model, output_dir)
    else:
        paths = merge_mcq(args.dataset, pred, output_jsonl, args.judge_model, output_dir)
    write_manifest_update(run_dir, {"merged": True, "merge_outputs": {k: str(v) for k, v in paths.items()}})
    return paths


def batch_to_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return dict(obj)


def api_error_payload(err: Exception) -> dict[str, Any]:
    payload = {
        "type": type(err).__name__,
        "message": str(err),
    }
    status_code = getattr(err, "status_code", None)
    if status_code is not None:
        payload["status_code"] = status_code
    request_id = getattr(err, "request_id", None)
    if request_id:
        payload["request_id"] = request_id
    return payload


def batch_endpoint_url(args: argparse.Namespace) -> str:
    return AZURE_BATCH_URL


def is_modelhub_endpoint(endpoint: str) -> bool:
    lowered = endpoint.rstrip("/").lower()
    return lowered == DEFAULT_SYNC_ENDPOINT.lower() or lowered.endswith("/api/modelhub/online/v2/crawl")


def resolved_batch_endpoint(args: argparse.Namespace, *, required: bool = True) -> str:
    endpoint = (
        args.batch_azure_endpoint
        or os.environ.get("AZURE_BATCH_ENDPOINT")
        or args.azure_endpoint
    )
    if not endpoint:
        if required:
            raise SystemExit(
                "missing Azure Batch endpoint; pass --batch-azure-endpoint or set AZURE_BATCH_ENDPOINT. "
                "Do not use TIKTOK_JUDGE_ENDPOINT/ModelHub for Batch."
            )
        return ""
    if is_modelhub_endpoint(endpoint) and not args.allow_modelhub_batch:
        raise SystemExit(
            "the configured endpoint is the ModelHub sync chat proxy, not an Azure Batch endpoint. "
            "Use an Azure OpenAI resource endpoint like https://<resource>.openai.azure.com/ "
            "or pass --allow-modelhub-batch to force a diagnostic attempt."
        )
    return endpoint


def build_client(args: argparse.Namespace):
    try:
        from openai import AzureOpenAI
    except ImportError as err:
        raise SystemExit("openai package is required for Azure Batch API") from err
    load_key_conf(args.key_conf)
    key = args.api_key or os.environ.get("AZURE_GPT_API_KEY")
    endpoint = resolved_batch_endpoint(args)
    if not key:
        raise SystemExit(
            f"missing AZURE_GPT_API_KEY; tried KEY_CONF={args.key_conf or os.environ.get('KEY_CONF') or DEFAULT_KEY_CONF}"
        )
    return AzureOpenAI(
        api_key=key,
        api_version=args.api_version,
        azure_endpoint=endpoint,
        timeout=args.timeout,
    )


def probe_batch(args: argparse.Namespace, run_dir: Path) -> None:
    client = build_client(args)
    try:
        files = client.files.list()
    except Exception as err:
        payload = api_error_payload(err)
        (run_dir / "probe_error.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_manifest_update(run_dir, {"probe_error": payload})
        raise SystemExit(f"Batch probe failed. See {run_dir / 'probe_error.json'}.") from err
    info = batch_to_dict(files)
    write_manifest_update(run_dir, {"probe_ok": True, "probe_files": info})
    print("Batch probe succeeded.")


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def write_manifest_update(run_dir: Path, updates: dict[str, Any]) -> None:
    manifest_file = run_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    manifest.update(updates)
    write_manifest(run_dir, manifest)


def read_saved_batch_id(run_dir: Path) -> str | None:
    p = run_dir / "batch_id.txt"
    if p.exists():
        return p.read_text(encoding="utf-8").strip() or None
    return None


def submit_batch(args: argparse.Namespace, run_dir: Path) -> str:
    existing = read_saved_batch_id(run_dir)
    if existing:
        print(f"already submitted: {existing}")
        return existing

    records = build_requests(
        args.dataset,
        Path(args.prediction_file).resolve(),
        args.judge_model,
        args.max_tokens,
        args.temperature,
        batch_endpoint_url(args),
    )
    input_jsonl = run_dir / "input.jsonl"
    write_jsonl(records, input_jsonl)
    manifest = {
        "dataset": args.dataset,
        "prediction_file": str(Path(args.prediction_file).resolve()),
        "judge_model": args.judge_model,
        "batch_provider": "azure",
        "batch_endpoint": resolved_batch_endpoint(args),
        "request_endpoint": batch_endpoint_url(args),
        "request_count": len(records),
        "input_jsonl": str(input_jsonl),
    }
    write_manifest(run_dir, manifest)

    if args.dry_run:
        print(f"dry-run: wrote {len(records)} requests to {input_jsonl}")
        return ""

    client = build_client(args)
    try:
        with input_jsonl.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint=batch_endpoint_url(args),
            completion_window=args.completion_window,
        )
    except Exception as err:
        payload = api_error_payload(err)
        (run_dir / "submit_error.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_manifest_update(run_dir, {"submitted": False, "submit_error": payload})
        raise SystemExit(
            "Azure Batch submission failed. "
            f"See {run_dir / 'submit_error.json'}; "
            "the endpoint/deployment may not support /files and /batches."
        ) from err
    batch_id = batch.id
    (run_dir / "batch_id.txt").write_text(batch_id + "\n", encoding="utf-8")
    write_manifest_update(run_dir, {"input_file_id": uploaded.id, "batch_id": batch_id, "submitted": True})
    print(f"submitted batch_id={batch_id} requests={len(records)} run_dir={run_dir}")
    return batch_id


def check_status(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    batch_id = args.batch_id or read_saved_batch_id(run_dir)
    if not batch_id:
        raise SystemExit(f"missing batch id; pass --batch-id or submit first in {run_dir}")
    client = build_client(args)
    try:
        batch = client.batches.retrieve(batch_id)
    except Exception as err:
        payload = api_error_payload(err)
        (run_dir / "status_error.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_manifest_update(run_dir, {"batch_id": batch_id, "status_error": payload})
        raise SystemExit(f"Azure Batch status check failed. See {run_dir / 'status_error.json'}.") from err
    info = batch_to_dict(batch)
    write_manifest_update(run_dir, {"batch_id": batch_id, "last_status": info})
    print(json.dumps({
        "id": info.get("id", batch_id),
        "status": info.get("status"),
        "output_file_id": info.get("output_file_id"),
        "error_file_id": info.get("error_file_id"),
    }, indent=2, ensure_ascii=False))
    return info


def download_batch(args: argparse.Namespace, run_dir: Path, status: dict[str, Any] | None = None) -> None:
    if status is None:
        status = check_status(args, run_dir)
    output_file_id = status.get("output_file_id")
    error_file_id = status.get("error_file_id")
    if not output_file_id and not error_file_id:
        print(f"batch status={status.get('status')} has no downloadable output yet")
        return
    client = build_client(args)
    try:
        if output_file_id:
            content = client.files.content(output_file_id).read()
            (run_dir / "output.jsonl").write_bytes(content)
            print(f"downloaded output: {run_dir / 'output.jsonl'}")
        if error_file_id:
            content = client.files.content(error_file_id).read()
            (run_dir / "error.jsonl").write_bytes(content)
            print(f"downloaded errors: {run_dir / 'error.jsonl'}")
    except Exception as err:
        payload = api_error_payload(err)
        (run_dir / "download_error.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_manifest_update(run_dir, {"download_error": payload})
        raise SystemExit(f"Azure Batch download failed. See {run_dir / 'download_error.json'}.") from err
    write_manifest_update(run_dir, {"downloaded": True})


def run_idempotent(args: argparse.Namespace, run_dir: Path) -> None:
    batch_id = read_saved_batch_id(run_dir)
    if not batch_id:
        batch_id = submit_batch(args, run_dir)
        if args.dry_run:
            return
    status = check_status(args, run_dir)
    if status.get("status") == "completed":
        download_batch(args, run_dir, status)
        merge_outputs(args, run_dir)
    elif status.get("status") in FINAL_BATCH_STATES:
        raise SystemExit(f"batch {batch_id} ended with status={status.get('status')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["probe", "submit", "status", "download", "merge", "run"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prediction-file", required=True)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--batch-azure-endpoint", default=None)
    parser.add_argument("--azure-endpoint", default=None, help="Deprecated alias for --batch-azure-endpoint.")
    parser.add_argument("--allow-modelhub-batch", action="store_true")
    parser.add_argument("--api-version", default=os.environ.get("AZURE_GPT_API_VERSION", DEFAULT_API_VERSION))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--key-conf", default=os.environ.get("KEY_CONF", DEFAULT_KEY_CONF))
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_key_conf(args.key_conf)
    endpoint = resolved_batch_endpoint(args, required=args.command != "merge")
    run_dir = run_dir_for(args, endpoint)

    if args.command == "probe":
        probe_batch(args, run_dir)
    elif args.command == "submit":
        submit_batch(args, run_dir)
    elif args.command == "status":
        check_status(args, run_dir)
    elif args.command == "download":
        download_batch(args, run_dir)
    elif args.command == "merge":
        paths = merge_outputs(args, run_dir)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2, ensure_ascii=False))
    elif args.command == "run":
        run_idempotent(args, run_dir)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
