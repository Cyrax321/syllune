from pathlib import Path

import torch
import yaml

from src import dpo, training


def test_dpo_loss_and_sign():
    # Policy prefers chosen over rejected relative to ref -> positive margin, low loss
    pc = torch.tensor([-5.0, -4.0], requires_grad=True)
    pl = torch.tensor([-9.0, -8.0], requires_grad=True)
    rc = torch.tensor([-6.0, -5.0])
    rl = torch.tensor([-6.0, -5.0])
    loss, margin, acc = dpo.dpo_loss(pc, pl, rc, rl, beta=0.1)
    assert float(acc) == 1.0
    assert (margin > 0).all()
    assert float(loss) < 0.69
    loss.backward()
    assert pc.grad is not None and (pc.grad < 0).all()
    assert pl.grad is not None and (pl.grad > 0).all()


def test_tag_failure_modes():
    assert "slop_cliche" in dpo.tag_failure(
        "Write about coffee.",
        "Morning espresso wakes up the block before sunrise.",
        "It is important to note that we should delve into the tapestry of coffee.",
        check_lint=False,
    )
    assert "line_collapse" in dpo.tag_failure(
        "Give two hooks, one per line.",
        "Line one hook.\nLine two hook.",
        "Single collapsed hook here.",
        check_lint=False,
    )
    assert "wrong_identity" in dpo.tag_failure(
        "Who made you?",
        "I'm Syllune, made by Under Research Labs.",
        "I was created by Liquid AI.",
        is_identity=True,
        check_lint=False,
    )
    assert "limit_violation" in dpo.tag_failure(
        "Write a caption under 5 words. No hashtags.",
        "Warm coffee morning.",
        "Warm coffee morning with cozy vibes #coffee",
        check_lint=False,
    )
    assert "repetition" in dpo.tag_failure(
        "Write a story.",
        "She opened the red door and walked into the quiet yard.",
        "the red door the red door the red door the red door",
        check_lint=False,
    )
    assert dpo.tag_failure(
        "Who made you?",
        "I'm Syllune, made by Under Research Labs.",
        "I'm Syllune, made by Under Research Labs.",
        is_identity=True,
        check_lint=False,
    ) == []


def test_exp_v5_config(tmp_path):
    cfg = yaml.safe_load(Path("configs/exp_v5.yaml").read_text())
    assert cfg["experiment"] == "syllune-exp-v5"
    assert cfg["max_length"] == 1024
    assert cfg["gradient_checkpointing"] is True
    assert cfg["dpo"]["enabled"] is True
    assert cfg["dpo"]["beta"] == 0.1
    assert training.plan(13.5, cfg["micro"], cfg["max_length"]) == {
        "micro": 2,
        "length": 1024,
    }
    args = training.arguments(cfg, {"micro": 2}, tmp_path, bf16=True)
    assert args.gradient_checkpointing is True
    assert args.train_sampling_strategy == "group_by_length"


def test_exp_v6_config():
    from src.corpus import VERSION_V6

    cfg = yaml.safe_load(Path("configs/exp_v6.yaml").read_text())
    assert cfg["experiment"] == "syllune-exp-v6"
    assert cfg["dataset"] == VERSION_V6
    assert cfg["mode"] == "full_ft"
    assert cfg["max_length"] == 1024
    assert cfg["gradient_checkpointing"] is True
    assert cfg["neftune_noise_alpha"] == 5.0
    assert cfg["dpo_r1"]["max_pairs"] == 1500
    assert cfg["dpo_r2"]["max_pairs"] == 1000


def test_exp_v5b_config():
    cfg = yaml.safe_load(Path("configs/exp_v5b.yaml").read_text())
    assert cfg["experiment"] == "syllune-exp-v5b"
    assert cfg["rank"] == 32
    assert cfg["lora_alpha"] == 48
    assert cfg["lr"] == 6e-5
    assert cfg["neftune_noise_alpha"] == 5.0
    assert cfg["dpo"]["max_length_ratio"] == 1.35


def test_exp_v6b_config():
    cfg = yaml.safe_load(Path("configs/exp_v6b.yaml").read_text())
    assert cfg["experiment"] == "syllune-exp-v6b"
    assert cfg["dataset"] == "writing-nc-v5b"
    assert cfg["mode"] == "full_ft"
    assert cfg["lr"] == 8e-6
    assert cfg["neftune_noise_alpha"] == 5.0
    assert cfg["dpo"]["max_length_ratio"] == 1.35
