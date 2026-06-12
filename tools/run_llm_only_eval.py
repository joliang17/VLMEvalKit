import argparse
import json
import os
from pathlib import Path

from vlmeval.dataset import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prediction-file", required=True)
    parser.add_argument("--judge", default="gpt-5.4-mini-2026-03-17")
    parser.add_argument("--provider", default="tiktok_azure")
    parser.add_argument("--nproc", type=int, default=32)
    parser.add_argument("--retry", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.dataset == "MathVista_MINI":
        os.environ["VLMEVAL_MATHVISTA_LLM_ONLY"] = "1"
    else:
        os.environ["VLMEVAL_MCQ_LLM_ONLY"] = "1"

    pred = Path(args.prediction_file)
    print(f"dataset={args.dataset}", flush=True)
    print(f"prediction_file={pred.resolve()}", flush=True)
    print(f"VLMEVAL_MCQ_LLM_ONLY={os.environ.get('VLMEVAL_MCQ_LLM_ONLY', '')}", flush=True)
    print(f"VLMEVAL_MATHVISTA_LLM_ONLY={os.environ.get('VLMEVAL_MATHVISTA_LLM_ONLY', '')}", flush=True)

    dataset = build_dataset(args.dataset)
    result = dataset.evaluate(
        str(pred),
        model=args.judge,
        provider=args.provider,
        nproc=args.nproc,
        retry=args.retry,
        timeout=args.timeout,
    )
    if hasattr(result, "to_dict"):
        result = result.to_dict(orient="records")
    print("RESULT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
