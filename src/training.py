import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


def plan(free, micro=None, max_length=None):
    if free < 8:
        raise RuntimeError("Need 8 GiB free GPU memory for the pilot")
    default = 4 if free >= 16 else 2 if free >= 12 else 1
    if micro is not None and micro not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8")
    return {
        "micro": micro
        if micro is not None and micro == 8 and free >= 12
        else min(default, micro or default),
        "length": max_length if max_length else (512 if free >= 12 else 256),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Seal(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        p = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        names = [
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "adapter_model.safetensors",
            "adapter_config.json",
        ]
        if (p / "scaler.pt").exists():
            names.append("scaler.pt")
        (p / "complete.json").write_text(json.dumps({k: digest(p / k) for k in names}))


def recover(root, requested="auto"):
    paths = sorted(
        root.glob("checkpoint-[0-9]*"),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )
    for p in paths:
        if requested != "auto" and p.resolve() != Path(requested).resolve():
            continue
        try:
            manifest = json.loads((p / "complete.json").read_text())
            if len(manifest) >= 6 and all(
                digest(p / k) == v for k, v in manifest.items()
            ):
                return str(p)
        except (OSError, ValueError):
            continue
    if paths or requested != "auto":
        raise RuntimeError(
            "No complete matching checkpoint. Use a fresh experiment name."
        )
    return None


def disable_incompatible_torchao(model):
    if getattr(model, "quantization_method", None) == "torchao":
        return
    from peft import import_utils as peft_imports
    from peft.tuners.lora import torchao as lora_torchao

    try:
        peft_imports.is_torchao_available()
    except ImportError as exc:
        if "torchao" not in str(exc).lower():
            raise
        if hasattr(peft_imports.is_torchao_available, "cache_clear"):
            peft_imports.is_torchao_available.cache_clear()
        lora_torchao.is_torchao_available = lambda: False


def adapter(model, cfg):
    set_seed(cfg["seed"])
    model.config.use_cache = False
    disable_incompatible_torchao(model)
    targets = cfg.get("target_modules", ["q_proj", "v_proj"])
    m = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["rank"],
            lora_alpha=cfg.get("lora_alpha", 2 * cfg["rank"]),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            target_modules=targets,
        ),
    )
    lora_count = len([k for k, _ in m.named_parameters() if "lora_A" in k])
    if targets == ["q_proj", "v_proj"]:
        assert lora_count == 12
    else:
        assert lora_count > 0
    m.print_trainable_parameters()
    return m


def arguments(cfg, profile, root, bf16):
    b = profile["micro"]
    assert cfg["batch"] % b == 0
    on_cuda = torch.cuda.is_available()
    kwargs = {}
    if cfg.get("group_by_length"):
        kwargs["train_sampling_strategy"] = "group_by_length"
    if on_cuda:
        kwargs["dataloader_pin_memory"] = True
        kwargs["dataloader_num_workers"] = cfg.get("num_workers", 2)
    if cfg.get("gradient_checkpointing"):
        kwargs["gradient_checkpointing"] = True
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if cfg.get("neftune_noise_alpha") is not None:
        kwargs["neftune_noise_alpha"] = float(cfg["neftune_noise_alpha"])
    return TrainingArguments(
        output_dir=str(root),
        per_device_train_batch_size=b,
        per_device_eval_batch_size=cfg.get("eval_batch", 16 if on_cuda else 1),
        gradient_accumulation_steps=cfg["batch"] // b,
        learning_rate=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0.0),
        num_train_epochs=cfg["epochs"],
        optim=cfg.get("optim", "adamw_torch_fused" if on_cuda else "adamw_torch"),
        lr_scheduler_type=cfg.get("lr_scheduler", "linear"),
        warmup_steps=cfg.get("warmup_steps", 1),
        bf16=bf16,
        fp16=not bf16,
        logging_steps=cfg.get("logging_steps", 1),
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=cfg["interval"],
        save_steps=cfg["interval"],
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg["seed"],
        report_to="none",
        restore_callback_states_from_checkpoint=True,
        **kwargs,
    )


def train(model, tok, encoded, cfg, profile, root, resume):
    if (
        "google.colab" not in sys.modules
        or not torch.cuda.is_available()
        or not Path("/content/drive/MyDrive").is_dir()
    ):
        raise RuntimeError("Training requires Colab CUDA and mounted Drive")
    if shutil.disk_usage(root).free < 2 * 2**30:
        raise RuntimeError("Drive needs 2 GiB free")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if cfg.get("gradient_checkpointing") and hasattr(
        model, "enable_input_require_grads"
    ):
        model.enable_input_require_grads()
    checkpoint = recover(root, resume)
    trainer = Trainer(
        model=model,
        args=arguments(cfg, profile, root, torch.cuda.is_bf16_supported()),
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(
            tok, label_pad_token_id=-100, pad_to_multiple_of=8
        ),
        callbacks=[
            Seal(),
            EarlyStoppingCallback(early_stopping_patience=cfg.get("patience", 2)),
        ],
    )
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
    except torch.cuda.OutOfMemoryError:
        raise RuntimeError(
            "Restart runtime, reduce MICRO and use a fresh experiment. Keep old states for recovery with original settings."
        ) from None
    return trainer
