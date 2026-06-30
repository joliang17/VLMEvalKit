import argparse
import json
import os
from pathlib import Path

from vlmeval.dataset import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prediction-file", required=True)
    parser.add_argument("--judge", default="gpt-4o-mini")
    parser.add_argument("--provider", default="")
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--retry", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--key-conf", default="")
    args = parser.parse_args()

    os.environ.pop("VLMEVAL_MCQ_LLM_ONLY", None)
    os.environ.pop("VLMEVAL_MATHVISTA_LLM_ONLY", None)

    pred = Path(args.prediction_file)
    print(f"dataset={args.dataset}", flush=True)
    print(f"prediction_file={pred.resolve()}", flush=True)
    print(f"VLMEVAL_MCQ_LLM_ONLY={os.environ.get('VLMEVAL_MCQ_LLM_ONLY', '')}", flush=True)
    print(f"VLMEVAL_MATHVISTA_LLM_ONLY={os.environ.get('VLMEVAL_MATHVISTA_LLM_ONLY', '')}", flush=True)

    dataset = build_dataset(args.dataset)
    judge_kwargs = dict(
        model=args.judge,
        provider=args.provider,
        nproc=args.nproc,
        retry=args.retry,
        timeout=args.timeout,
        temperature=args.temperature,
        key_conf=args.key_conf or None,
    )
    if args.max_tokens is not None:
        judge_kwargs["max_tokens"] = args.max_tokens

    result = dataset.evaluate(str(pred), **judge_kwargs)
    if hasattr(result, "to_dict"):
        result = result.to_dict(orient="records")
    print("RESULT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
