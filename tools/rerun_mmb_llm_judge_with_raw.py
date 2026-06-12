import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from vlmeval.dataset import build_dataset
from vlmeval.dataset.utils.judge_util import build_judge
from vlmeval.dataset.utils.multiple_choice import (
    build_choices,
    build_option_str,
    build_prompt,
    can_infer,
    report_acc,
)
from vlmeval.smp import dump, load


_thread_local = threading.local()


def json_default(obj):
    if pd.isna(obj):
        return None
    try:
        return int(obj)
    except Exception:
        return str(obj)


def get_model(args):
    model = getattr(_thread_local, "model", None)
    if model is None:
        model = build_judge(
            model=args.judge,
            provider=args.provider,
            retry=args.api_retry,
            timeout=args.timeout,
        )
        _thread_local.model = model
    return model


def judge_row(args, row):
    item = row.to_dict()
    choices = build_choices(item)
    option_str = build_option_str(choices)
    prompt = build_prompt(item["question"], option_str, item["prediction"])
    attempts = []
    parsed = None

    for attempt_idx in range(1, args.match_retry + 1):
        raw = get_model(args).generate(prompt)
        parsed = can_infer(raw, choices)
        attempts.append(
            {
                "attempt": attempt_idx,
                "raw_response": raw,
                "parsed_option": parsed,
                "correct": parsed == item["GT"],
            }
        )
        if parsed:
            break

    return {
        "index": int(item["index"]),
        "g_index": int(item["g_index"]),
        "answer": item["GT"],
        "choices": choices,
        "question": item["question"],
        "model_prediction": item["prediction"],
        "prompt": prompt,
        "attempts": attempts,
        "final_parsed_option": parsed,
        "hit": int(parsed == item["GT"]),
    }


def judge_group(args, group_df):
    group_df = group_df.sort_values("index")
    rows = [judge_row(args, row) for _, row in group_df.iterrows()]
    hit = int(all(row["hit"] for row in rows))
    log_parts = []
    for row in rows:
        parsed = row["final_parsed_option"]
        last_raw = row["attempts"][-1]["raw_response"] if row["attempts"] else ""
        log_parts.append(
            f"Index {row['index']}: Answer is {row['answer']}; "
            f"LLM parsed is {parsed}; Raw response is {last_raw}"
        )
    return {
        "g_index": int(group_df.iloc[0]["g_index"]),
        "hit": hit,
        "rows": rows,
        "log": "\n".join(log_parts),
    }


def load_completed(jsonl_path):
    completed = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                completed.add(int(json.loads(line)["g_index"]))
            except Exception:
                continue
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-file", required=True)
    parser.add_argument("--dataset", default="MMBench_DEV_EN")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--judge", default="gpt-5.4-mini-2026-03-17")
    parser.add_argument("--provider", default="tiktok_azure")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--api-retry", type=int, default=6)
    parser.add_argument("--match-retry", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    os.environ["VLMEVAL_MCQ_LLM_ONLY"] = "1"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / "raw_llm_judge_outputs.jsonl"
    summary_json = out_dir / "summary.json"
    result_xlsx = out_dir / "llm_judge_raw_result.xlsx"
    acc_csv = out_dir / "llm_judge_raw_acc.csv"

    dataset = build_dataset(args.dataset)
    meta = dataset.data
    answer_map = {int(i): a for i, a in zip(meta["index"], meta["answer"])}

    data = load(args.prediction_file)
    data = data.sort_values("index")
    for key in list(data.keys()):
        data[key.lower() if key not in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") else key] = data.pop(key)
    data["index"] = data["index"].astype(int)
    data = data[data["index"].isin(answer_map)].copy()
    data["GT"] = [answer_map[int(idx)] for idx in data["index"]]
    data["g_index"] = [int(idx % 1000000) for idx in data["index"]]

    main_indices = set(data[data["index"] == data["g_index"]]["g_index"].astype(int))
    groups = [g for _, g in data.groupby("g_index") if int(g.iloc[0]["g_index"]) in main_indices]
    completed = load_completed(raw_jsonl)
    groups = [g for g in groups if int(g.iloc[0]["g_index"]) not in completed]

    print(f"prediction_file={Path(args.prediction_file).resolve()}", flush=True)
    print(f"out_dir={out_dir.resolve()}", flush=True)
    print(f"completed_groups={len(completed)} pending_groups={len(groups)}", flush=True)

    lock = threading.Lock()
    if groups:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(judge_group, args, g) for g in groups]
            for done, future in enumerate(as_completed(futures), 1):
                record = future.result()
                with lock:
                    with raw_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
                    print(
                        f"[{done}/{len(groups)}] g_index={record['g_index']} hit={record['hit']}",
                        flush=True,
                    )

    records = []
    with raw_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    records = sorted(records, key=lambda x: int(x["g_index"]))

    hit_map = {int(r["g_index"]): r["hit"] for r in records}
    log_map = {int(r["g_index"]): r["log"] for r in records}
    eval_rows = data[data["index"] == data["g_index"]].copy()
    eval_rows["hit"] = [hit_map.get(int(idx), 0) for idx in eval_rows["index"]]
    eval_rows["log"] = [log_map.get(int(idx), "") for idx in eval_rows["index"]]
    dump(eval_rows, str(result_xlsx))
    acc = report_acc(eval_rows)
    dump(acc, str(acc_csv))

    summary = {
        "dataset": args.dataset,
        "prediction_file": str(Path(args.prediction_file).resolve()),
        "judge": args.judge,
        "provider": args.provider,
        "raw_jsonl": str(raw_jsonl.resolve()),
        "result_xlsx": str(result_xlsx.resolve()),
        "acc_csv": str(acc_csv.resolve()),
        "groups": len(records),
        "accuracy": acc.to_dict(orient="records"),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY=" + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
