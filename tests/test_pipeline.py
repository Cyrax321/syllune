import json
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest

from src import benchmark, data, session, training


def test_notebook():
    book = nbformat.read("notebooks/train_lfm_creative.ipynb", 4)
    nbformat.validate(book)
    assert len(book.cells) == 46
    assert "TRAIN = False" in book.cells[1].source
    for c in book.cells[1::2]:
        compile(c.source, "cell", "exec")
        assert not c.outputs


def test_seed(tmp_path):
    path = data.seed_file(Path("data/seed.tsv"), tmp_path / "seed.jsonl")
    splits, meta = data.prepare(path, "seed-v1", 42)
    assert meta["counts"] == {"train": 52, "validation": 6, "test": 6}
    assert sum(len({r["family"] for r in s}) for s in splits.values()) == 32
    first = json.loads(path.read_text().splitlines()[0])
    for answer in [
        first["answer"],
        "contact me at abc@example.org",
        benchmark.briefs[0],
    ]:
        path.write_text(
            json.dumps(dict(first, answer=answer)) + "\n" + json.dumps(first)
        )
        with pytest.raises(ValueError, match="PII|overlap|Duplicate"):
            data.prepare(path, "seed-v1", 42)


def test_benchmark(tmp_path, monkeypatch):
    assert len({c["prompt"] for c in benchmark.cases()}) == 107
    monkeypatch.setattr(
        benchmark,
        "generate",
        lambda *args: {"answer": "Nice.", "ended": True, "tokens": 1, "seconds": 1},
    )
    rows = benchmark.run(None, None, "instruction", tmp_path, 96, True)
    assert len(rows) == 12
    assert not next(r for r in rows if r["id"].startswith("thread"))["format_ok"]


def test_recovery(tmp_path):
    assert training.recover(tmp_path) is None
    for step in (4, 8):
        p = tmp_path / f"checkpoint-{step}"
        p.mkdir()
        for name in [
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "adapter_model.safetensors",
            "adapter_config.json",
        ]:
            (p / name).write_text("ok")
        training.Seal().on_save(
            SimpleNamespace(output_dir=tmp_path),
            SimpleNamespace(global_step=step),
            None,
        )
    assert training.recover(tmp_path) == str(p)
    (p / "optimizer.pt").write_text("broken")
    assert training.recover(tmp_path).endswith("checkpoint-4")
    with pytest.raises(RuntimeError):
        training.recover(tmp_path, str(p))


def test_guards(tmp_path):
    session.lock(tmp_path, {"sha": "first"})
    with pytest.raises(RuntimeError):
        session.lock(tmp_path, {"sha": "other"})
    with pytest.raises(RuntimeError):
        training.plan(5)
    assert [training.plan(i)["micro"] for i in (8, 12, 16)] == [1, 2, 4]
    with pytest.raises(RuntimeError, match="Colab"):
        training.train(None, None, None, None, None, tmp_path, "auto")


def test_writing_manifest():
    import yaml

    from src.corpus import VERSION

    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    assert cfg["dataset"] == VERSION
    selected = json.loads(Path("data/manifests/writing.json").read_text())
    assert len(selected) == 320
    assert {k.split("/")[0] for k in selected} == {"posts", "no", "oasst"}
    assert {v["family"] for k, v in selected.items() if k.startswith("posts/")} == {
        "neuml"
    }
    assert {
        "instagram",
        "linkedin",
        "x",
        "text",
        "social",
        "story",
        "copy",
        "rewrite",
        "video",
        "poetry",
    } == {v["category"] for v in selected.values()}


def test_draft_constraints():
    from src.inference import meets_limits

    assert meets_limits("under 3 words. No hashtags.", "Sunny Sunday")
    assert not meets_limits("under 3 words.", "A sunny Sunday")
    assert not meets_limits("without hashtags", "Sunny #Sunday")
    assert not meets_limits("at most 5 characters", "Sunday")
