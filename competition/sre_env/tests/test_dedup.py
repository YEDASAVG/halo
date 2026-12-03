"""The duplicate check passes generated splits and catches an exact and a near copy across splits."""

import json

from competition.sre_env.dedup_check import DEFAULT_THRESHOLD, main
from competition.sre_env.generate import generate_split


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_generated_splits_have_no_duplicates(tmp_path):
    _write(tmp_path / "train.jsonl", generate_split("train", 120, 0))
    _write(tmp_path / "eval.jsonl", generate_split("eval", 60, 1_000_000))
    assert main([str(tmp_path / "train.jsonl"), str(tmp_path / "eval.jsonl")]) == 0


def test_exact_and_near_copies_are_caught(tmp_path, capsys):
    train = generate_split("train", 120, 0)
    evaluation = generate_split("eval", 60, 1_000_000)
    exact = {**train[3], "item_id": "eval-copy", "split": "eval"}
    near = {**train[7], "item_id": "eval-near", "split": "eval", "prompt": "Reworded: " + train[7]["prompt"][::-1]}
    _write(tmp_path / "train.jsonl", train)
    _write(tmp_path / "eval.jsonl", [*evaluation, exact, near])
    assert main([str(tmp_path / "train.jsonl"), str(tmp_path / "eval.jsonl")]) == 1
    out = capsys.readouterr().out
    assert f"exact duplicate: {train[3]['item_id']} ~ eval-copy" in out
    near_line = next(line for line in out.splitlines() if "eval-near" in line)
    assert (
        near_line.startswith("near duplicate") and float(near_line.rsplit("(", 1)[1].rstrip(")")) >= DEFAULT_THRESHOLD
    )
