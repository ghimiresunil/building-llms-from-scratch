"""scripts/eval_base.py end to end on this repo's checkpoints, with no network access."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from src.benchmarks import Example

TEXT = ["Once upon a time there was a cat. The cat sat on the mat."] * 5


def _data(tmp_path: Path, spec: dict) -> None:
    tokens = (
        np.random.RandomState(0).randint(0, 260, size=64 * 128 + 1).astype(np.int32)
    )
    for name in ("train", "val"):
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            f.create_dataset("tokens", data=tokens)
            f["tokens"].attrs["tokenizer"] = json.dumps(spec)
            f["tokens"].attrs["vocab_size"] = 512


def _fake_examples(task, limit=None) -> list[Example]:  # type: ignore[no-untyped-def]
    if task.kind == "lambada":
        return [Example("Once upon a time there was a", (" cat",), 0)] * 3
    return [
        Example(
            "Question: Where did the cat sit?\nAnswer:",
            (" on the mat", " in a tree"),
            0,
        ),
        Example(
            "Question: What was there?\nAnswer:", (" a dog", " a cat", " a car"), 1
        ),
    ]


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["classic", "modern"])
def test_eval_base_scores_a_trained_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    from scripts import eval_base, train_transformer
    from src.tokenizer import BPETokenizer, tokenizer_spec

    _data(tmp_path, tokenizer_spec(BPETokenizer.train(TEXT, vocab_size=260)))
    ckpt = tmp_path / "m.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_transformer.py",
            "--preset",
            "tiny",
            "--arch",
            arch,
            "--device",
            "cpu",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--eval-every",
            "1000",
            "--train-path",
            str(tmp_path / "train.h5"),
            "--dev-path",
            str(tmp_path / "val.h5"),
            "--out-path",
            str(ckpt),
            "--checkpoint-dir",
            str(tmp_path / "ck"),
        ],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        train_transformer.main()

    out = tmp_path / "results.jsonl"
    monkeypatch.setattr(eval_base, "load_examples", _fake_examples)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_base.py", "--ckpt", str(ckpt), "--device", "cpu", "--append", str(out)],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        eval_base.main()

    row = json.loads(out.read_text().splitlines()[-1])
    blob = json.dumps(row)
    for task in ("arc_easy", "arc_challenge", "lambada"):
        assert task in blob
    assert "NaN" not in blob
