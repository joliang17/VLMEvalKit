import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd


def load_tool():
    spec = importlib.util.spec_from_file_location(
        "run_gpt_batch_llm_judge",
        "tools/run_gpt_batch_llm_judge.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_batch_output(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for cid, text in rows:
            f.write(json.dumps({
                "custom_id": cid,
                "response": {
                    "status_code": 200,
                    "body": {
                        "choices": [
                            {"message": {"content": text}}
                        ]
                    },
                },
            }) + "\n")


def test_build_mcq_requests(tmp_path):
    tool = load_tool()
    pred = tmp_path / "model_MMStar.xlsx"
    pd.DataFrame([
        {
            "index": 7,
            "question": "Pick the color",
            "answer": "A",
            "A": "red",
            "B": "blue",
            "prediction": "The answer is red.",
        }
    ]).to_excel(pred, index=False)

    records = tool.build_requests("MMStar", pred, "gpt-test", 32, None)

    assert len(records) == 1
    assert records[0]["custom_id"] == "MMStar:7"
    assert records[0]["method"] == "POST"
    assert records[0]["url"] == "/chat/completions"
    assert records[0]["body"]["model"] == "gpt-test"
    assert "Pick the color" in records[0]["body"]["messages"][0]["content"]


def test_batch_endpoint_rejects_modelhub_by_default():
    tool = load_tool()
    args = argparse.Namespace(
        batch_azure_endpoint=tool.DEFAULT_SYNC_ENDPOINT,
        azure_endpoint=None,
        allow_modelhub_batch=False,
    )

    try:
        tool.resolved_batch_endpoint(args)
    except SystemExit as err:
        assert "ModelHub sync chat proxy" in str(err)
    else:
        raise AssertionError("ModelHub endpoint should be rejected for Batch by default")


def test_batch_endpoint_allows_modelhub_when_forced():
    tool = load_tool()
    args = argparse.Namespace(
        batch_azure_endpoint=tool.DEFAULT_SYNC_ENDPOINT,
        azure_endpoint=None,
        allow_modelhub_batch=True,
    )

    assert tool.resolved_batch_endpoint(args) == tool.DEFAULT_SYNC_ENDPOINT


def test_batch_endpoint_url_is_azure_chat_completions():
    tool = load_tool()
    args = argparse.Namespace()

    assert tool.batch_endpoint_url(args) == "/chat/completions"


def test_merge_mcq_uses_custom_id_not_order(tmp_path, monkeypatch):
    tool = load_tool()
    pred = tmp_path / "model_MMStar.xlsx"
    pd.DataFrame([
        {"index": 1, "question": "Q1", "answer": "A", "A": "cat", "B": "dog", "prediction": "cat"},
        {"index": 2, "question": "Q2", "answer": "B", "A": "red", "B": "blue", "prediction": "blue"},
    ]).to_excel(pred, index=False)
    out = tmp_path / "output.jsonl"
    write_batch_output(out, [("MMStar:2", "B"), ("MMStar:1", "A")])
    monkeypatch.setattr(tool, "answer_map_for", lambda dataset: {1: "A", 2: "B"})

    paths = tool.merge_mcq("MMStar", pred, out, "gpt-test", tmp_path)
    scored = pd.read_excel(paths["record_file"])

    assert scored["hit"].tolist() == [1, 1]
    assert paths["score_file"].exists()


def test_merge_circular_mcq_groups_rows(tmp_path, monkeypatch):
    tool = load_tool()
    pred = tmp_path / "model_MMBench_DEV_EN.xlsx"
    pd.DataFrame([
        {"index": 1, "question": "Q1", "answer": "A", "A": "cat", "B": "dog", "prediction": "cat"},
        {"index": 1000001, "question": "Q1 rolled", "answer": "A", "A": "cat", "B": "dog", "prediction": "cat"},
        {"index": 2, "question": "Q2", "answer": "B", "A": "red", "B": "blue", "prediction": "blue"},
        {"index": 1000002, "question": "Q2 rolled", "answer": "B", "A": "red", "B": "blue", "prediction": "blue"},
    ]).to_excel(pred, index=False)
    out = tmp_path / "output.jsonl"
    write_batch_output(out, [
        ("MMBench_DEV_EN:1000002", "B"),
        ("MMBench_DEV_EN:1", "A"),
        ("MMBench_DEV_EN:2", "B"),
        ("MMBench_DEV_EN:1000001", "A"),
    ])
    monkeypatch.setattr(tool, "answer_map_for", lambda dataset: {1: "A", 1000001: "A", 2: "B", 1000002: "B"})

    paths = tool.merge_mcq("MMBench_DEV_EN", pred, out, "gpt-test", tmp_path)
    scored = pd.read_excel(paths["record_file"])

    assert scored["index"].tolist() == [1, 2]
    assert scored["hit"].tolist() == [1, 1]


def test_run_does_not_resubmit_existing_batch(tmp_path, monkeypatch):
    tool = load_tool()
    pred = tmp_path / "model_MMStar.xlsx"
    pd.DataFrame([
        {"index": 1, "question": "Q1", "answer": "A", "A": "cat", "B": "dog", "prediction": "cat"},
    ]).to_excel(pred, index=False)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "batch_id.txt").write_text("batch_123\n", encoding="utf-8")

    calls = {"submit": 0, "status": 0}

    def fake_submit(args, rd):
        calls["submit"] += 1
        return "batch_new"

    def fake_status(args, rd):
        calls["status"] += 1
        return {"id": "batch_123", "status": "running"}

    monkeypatch.setattr(tool, "submit_batch", fake_submit)
    monkeypatch.setattr(tool, "check_status", fake_status)
    args = argparse.Namespace(dry_run=False)

    tool.run_idempotent(args, run_dir)

    assert calls == {"submit": 0, "status": 1}


def test_merge_mathvista_outputs_score(tmp_path):
    tool = load_tool()
    pred = tmp_path / "model_MathVista_MINI.xlsx"
    pd.DataFrame([
        {
            "index": 1,
            "question": "1+1?",
            "choices": "['1', '2']",
            "answer": "2",
            "answer_option": "B",
            "question_type": "multi_choice",
            "answer_type": "text",
            "task": "math",
            "skills": "['arithmetic']",
            "prediction": "It is 2.",
        }
    ]).to_excel(pred, index=False)
    out = tmp_path / "output.jsonl"
    write_batch_output(out, [("MathVista_MINI:1", "B")])

    paths = tool.merge_mathvista(pred, out, "gpt-test", tmp_path)

    assert paths["record_file"].exists()
    assert paths["pkl_file"].exists()
    score = pd.read_csv(paths["score_file"])
    assert float(score[score["Task&Skill"] == "Overall"]["acc"].iloc[0]) == 100.0
