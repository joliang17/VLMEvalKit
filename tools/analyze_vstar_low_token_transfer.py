#!/usr/bin/env python3
"""Analyze VStar low-token transfer and R_res rescue metrics."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def load_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".pkl":
        df = pd.read_pickle(path)
    elif path.suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    required = {"index", "category", "answer", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return df.copy()


def first_choice(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    match = re.search(r"\b([ABCD])\b", text.upper())
    return match.group(1) if match else ""


def with_hit(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df[["index", "category", "answer", "prediction"]].copy()
    out[f"{prefix}_pred"] = out["prediction"].map(first_choice)
    out[f"{prefix}_hit"] = out[f"{prefix}_pred"] == out["answer"].astype(str).str.upper()
    return out.drop(columns=["prediction"])


def acc(hit: pd.Series) -> float:
    return float(hit.mean()) if len(hit) else float("nan")


def metrics_for(df: pd.DataFrame, hit_col: str) -> dict[str, float | int]:
    direct = df["category"].eq("direct_attributes")
    rel = df["category"].eq("relative_position")
    return {
        "n": int(len(df)),
        "overall": acc(df[hit_col]),
        "direct_attributes": acc(df.loc[direct, hit_col]),
        "relative_position": acc(df.loc[rel, hit_col]),
    }


def latest_vstar_pkl(root: Path, model_name: str) -> Path | None:
    pattern = f"{model_name}/T*/{model_name}_VStarBench.pkl"
    matches = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime)
    if matches:
        return matches[-1]
    direct = root / model_name / f"{model_name}_VStarBench.pkl"
    return direct if direct.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs_vllm_curated/low_token_attention_eval_20260624"),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--models",
        nargs="*",
        default=[
            "qwen3vl2b_seqopsd_ckpt150",
            "qwen3vl2b_recoverable55",
            "qwen3vl2b_structural217",
            "qwen3vl2b_ravad600",
        ],
    )
    args = parser.parse_args()

    root = args.root.resolve()
    base_paths = {
        "base_fixed_256": latest_vstar_pkl(root, "qwen3vl2b_base_fixed_256"),
        "base_fixed_1536": latest_vstar_pkl(root, "qwen3vl2b_base_fixed_1536"),
        "base_dynamic": latest_vstar_pkl(root, "qwen3vl2b_base_dynamic_default"),
    }
    missing_base = [k for k, v in base_paths.items() if v is None]
    if missing_base:
        raise FileNotFoundError(f"Missing base outputs: {missing_base}")

    merged = None
    for name, path in base_paths.items():
        part = with_hit(load_frame(path), name)
        keep = ["index", "category", "answer", f"{name}_pred", f"{name}_hit"]
        part = part[keep]
        merged = part if merged is None else merged.merge(part, on=["index", "category", "answer"])

    assert merged is not None
    direct = merged["category"].eq("direct_attributes")
    r_res_1536 = direct & ~merged["base_fixed_256_hit"] & merged["base_fixed_1536_hit"]
    r_res_dynamic = direct & ~merged["base_fixed_256_hit"] & merged["base_dynamic_hit"]
    base256_direct_correct = direct & merged["base_fixed_256_hit"]
    base256_relative_correct = merged["category"].eq("relative_position") & merged["base_fixed_256_hit"]

    summary: dict[str, object] = {
        "root": str(root),
        "base_paths": {k: str(v) for k, v in base_paths.items()},
        "sets": {
            "direct_total": int(direct.sum()),
            "relative_total": int(merged["category"].eq("relative_position").sum()),
            "r_res_1536_direct": int(r_res_1536.sum()),
            "r_res_dynamic_direct": int(r_res_dynamic.sum()),
            "base256_direct_correct": int(base256_direct_correct.sum()),
            "base256_relative_correct": int(base256_relative_correct.sum()),
        },
        "models": {},
    }

    for base_model in args.models:
        model_rows = {}
        for condition in ["fixed_256", "fixed_1536", "dynamic_default"]:
            model_name = f"{base_model}_{condition}"
            path = latest_vstar_pkl(root, model_name)
            if path is None:
                model_rows[condition] = {"status": "missing"}
                continue
            hit_name = model_name
            part = with_hit(load_frame(path), hit_name)
            work = merged.merge(
                part[["index", f"{hit_name}_pred", f"{hit_name}_hit"]],
                on="index",
            )
            hit_col = f"{hit_name}_hit"
            row = metrics_for(work, hit_col)
            row.update(
                {
                    "path": str(path),
                    "r_res_1536_rescue": acc(work.loc[r_res_1536, hit_col]),
                    "r_res_1536_rescue_n": int(r_res_1536.sum()),
                    "r_res_dynamic_rescue": acc(work.loc[r_res_dynamic, hit_col]),
                    "r_res_dynamic_rescue_n": int(r_res_dynamic.sum()),
                    "base256_direct_correct_keep": acc(work.loc[base256_direct_correct, hit_col]),
                    "base256_direct_correct_n": int(base256_direct_correct.sum()),
                    "base256_relative_correct_keep": acc(work.loc[base256_relative_correct, hit_col]),
                    "base256_relative_correct_n": int(base256_relative_correct.sum()),
                }
            )
            model_rows[condition] = row
        summary["models"][base_model] = model_rows

    out = args.output or (root / "analysis_vstar_low_token_transfer.json")
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Wrote {out}")
    print("Base sets:", json.dumps(summary["sets"], sort_keys=True))
    for model, rows in summary["models"].items():
        print(f"\n{model}")
        for condition, row in rows.items():
            if row.get("status") == "missing":
                print(f"  {condition}: missing")
                continue
            print(
                "  {cond}: overall={overall:.4f} direct={direct:.4f} rel={rel:.4f} "
                "R1536={r1536:.4f} Rdyn={rdyn:.4f} keepD={keepd:.4f} keepR={keepr:.4f}".format(
                    cond=condition,
                    overall=row["overall"],
                    direct=row["direct_attributes"],
                    rel=row["relative_position"],
                    r1536=row["r_res_1536_rescue"],
                    rdyn=row["r_res_dynamic_rescue"],
                    keepd=row["base256_direct_correct_keep"],
                    keepr=row["base256_relative_correct_keep"],
                )
            )


if __name__ == "__main__":
    main()
