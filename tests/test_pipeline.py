import json
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest

from src import benchmark, data, session, training


def test_notebook():
    book = nbformat.read("notebooks/train_syllune.ipynb", 4)
    nbformat.validate(book)
    assert len(book.cells) == 46
    assert "TRAIN = True" in book.cells[1].source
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
    assert len({c["prompt"] for c in benchmark.cases()}) == 120
    monkeypatch.setattr(
        benchmark,
        "generate",
        lambda *args: {"answer": "Nice.", "ended": True, "tokens": 1, "seconds": 1},
    )
    rows = benchmark.run(None, None, "instruction", tmp_path, 96, True)
    assert len(rows) == 21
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


def test_disable_incompatible_torchao(monkeypatch):
    from peft import import_utils as peft_imports
    from peft.tuners.lora import torchao as lora_torchao

    def bad_torchao():
        raise ImportError(
            "Found an incompatible version of torchao. Found version 0.10.0, "
            "but only versions above 0.16.0 are supported"
        )

    def unrelated_error():
        raise ImportError("missing unrelated package")

    monkeypatch.setattr(peft_imports, "is_torchao_available", bad_torchao)
    monkeypatch.setattr(lora_torchao, "is_torchao_available", bad_torchao)

    training.disable_incompatible_torchao(SimpleNamespace())
    assert lora_torchao.is_torchao_available() is False

    monkeypatch.setattr(lora_torchao, "is_torchao_available", bad_torchao)
    training.disable_incompatible_torchao(
        SimpleNamespace(quantization_method="torchao")
    )
    assert lora_torchao.is_torchao_available is bad_torchao

    monkeypatch.setattr(peft_imports, "is_torchao_available", unrelated_error)
    with pytest.raises(ImportError, match="unrelated"):
        training.disable_incompatible_torchao(SimpleNamespace())


def test_exp_v3_config_and_filters(tmp_path):
    import yaml

    from src.corpus import VERSION_V3, is_clean_v3_pair

    cfg = yaml.safe_load(Path("configs/exp_v3.yaml").read_text())
    assert cfg["dataset"] == VERSION_V3
    assert cfg["experiment"] == "syllune-exp-v3"
    assert cfg["epochs"] >= 2
    assert cfg["identity_repeat"] >= 3
    assert "w1" in cfg["target_modules"] and "out_proj" in cfg["target_modules"]
    args = training.arguments(cfg, {"micro": 2}, tmp_path, bf16=True)
    assert args.lr_scheduler_type.value == "cosine"
    assert args.warmup_steps == 0.05
    assert args.weight_decay == 0.01
    assert args.train_sampling_strategy == "group_by_length"
    assert training.plan(13.5, 8)["micro"] == 8

    assert is_clean_v3_pair(
        "Write three distinct hooks about repairing a bicycle.",
        "One bolt was loose.\nTwo brakes stopped rubbing.\nThree miles felt effortless again.",
    )
    assert is_clean_v3_pair(
        "Write a LinkedIn post about teamwork.",
        "As an AI language model, I believe we should delve into teamwork.",
    ) is False
    assert not is_clean_v3_pair("Say hi.", "Hello there friend.")


def test_exp_v4_config_and_stats(tmp_path):
    import yaml

    from scripts.compare_runs import mcnemar_exact_p, wilson_ci
    from src.corpus import VERSION_V4
    from src.identity import EXAMPLES, PROBES, matches

    cfg = yaml.safe_load(Path("configs/exp_v4.yaml").read_text())
    assert cfg["dataset"] == VERSION_V4
    assert cfg["experiment"] == "syllune-exp-v4"
    assert cfg["lr"] == 5e-5
    assert cfg["lora_alpha"] == 16
    assert cfg["lora_dropout"] == 0.1
    assert cfg["identity_repeat"] == 5
    # Held-out probes must never enter training examples
    train_prompts = {p.casefold() for p, _ in EXAMPLES}
    assert all(pr.casefold() not in train_prompts for pr in PROBES)
    # Every identity example should reinforce both name and lab
    assert all(matches(ans) for _, ans in EXAMPLES)
    lo, hi = wilson_ci(94, 115)
    assert 0.7 < lo < hi < 0.9
    assert mcnemar_exact_p(10, 0) < 0.01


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


def test_quality():
    from src import quality

    assert quality.flags("This is an test of the the checker.")
    source = "The mean fell from 8.4% to 6.1%. This may reflect variation."
    assert not quality.science_check(source, source)
    assert len(quality.science_check(source, "The change caused a fall to 6.1%.")) == 3
    assert quality.science_check("No effect in -2.5%", "Effect in 2.5%")
    assert quality.normalize("Hello , world .") == "Hello, world."
    assert quality.normalize("a part") != quality.normalize("apart")
    assert not quality.evidence(
        {"answer": "It has an error.", "references": ["It has no errors."]}
    )["reference_match"]


def test_no_evaluation_training_records():
    files = Path("data/manifests")
    extra = json.loads((files / "extra.json").read_text())
    assert not any("jfleg" in k for k in extra)
    for ref, r in extra.items():
        if ref.startswith(("title/", "edit/")):
            assert r["family"] == "arxiv-" + ref.split("/")[1]
        if ref.startswith("proof/"):
            assert "no/" + ref.split("/")[1] not in json.loads(
                (files / "writing.json").read_text()
            )
