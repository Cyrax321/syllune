"""Pure-PyTorch Direct Preference Optimization (Rafailov et al., 2023) for writing quality.

No external TRL dependency required. Chosen responses are verified human targets
(or unified project identity targets). Rejected responses are on-policy weak outputs
from the SFT checkpoint tagged by observable quality/format failure modes.
"""

import math
import random
import re
from collections import Counter

import torch
import torch.nn.functional as F

from . import data, quality
from . import identity as branding
from .corpus import SLOP_RE
from .inference import meets_limits, prefix


def repeat3(text):
    words = re.findall(r"\b\w+\b", text.lower())
    grams = list(zip(words, words[1:], words[2:]))
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def prompt_overlap(prompt, output):
    pw = set(data.key(prompt).split())
    ow = set(data.key(output).split())
    return len(pw & ow) / max(1, len(ow))


def tag_failure(prompt, chosen, rejected, is_identity=False, check_lint=True):
    """Return a list of observable quality/format failure tags, or [] if not clearly worse."""
    rej = rejected.strip()
    if not rej:
        return ["empty"]
    if rej.casefold() == chosen.strip().casefold():
        return []
    tags = []
    if is_identity and not branding.matches(rej):
        tags.append("wrong_identity")
    if SLOP_RE.search(rej) and not SLOP_RE.search(chosen):
        tags.append("slop_cliche")
    if not meets_limits(prompt, rej) and meets_limits(prompt, chosen):
        tags.append("limit_violation")
    chosen_lines = sum(bool(line.strip()) for line in chosen.splitlines())
    rej_lines = sum(bool(line.strip()) for line in rej.splitlines())
    if chosen_lines >= 2 and rej_lines == 1:
        tags.append("line_collapse")
    if repeat3(rej) > max(0.05, repeat3(chosen) + 0.03):
        tags.append("repetition")
    cw, rw = len(chosen.split()), len(rej.split())
    if cw >= 8 and rw > max(cw + 12, int(cw * 1.45)):
        tags.append("too_verbose")
    if cw >= 12 and rw < max(4, int(cw * 0.45)):
        tags.append("too_short")
    if rw >= 5 and prompt_overlap(prompt, rej) >= 0.72 and prompt_overlap(prompt, chosen) < 0.65:
        tags.append("prompt_echo")
    if check_lint:
        try:
            if len(quality.flags(rej)) > len(quality.flags(chosen)):
                tags.append("lint_error")
        except (OSError, RuntimeError, ValueError):
            # Offline linter failure should not drop a valid preference pair.
            return tags
    return tags


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    """Compute exact DPO loss, reward margins, and pairwise accuracy."""
    chosen_rewards = beta * (policy_chosen - ref_chosen)
    rejected_rewards = beta * (policy_rejected - ref_rejected)
    margin = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margin).mean()
    acc = (margin > 0).float().mean()
    return loss, margin.detach(), acc.detach()


def sequence_logprobs(model, input_ids, attention_mask, labels):
    """Sum of exact FP32 token log-probabilities over non-masked response tokens."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (log_probs * mask).sum(dim=-1)


def _pad_batch(items, pad_id, device):
    max_len = max(len(x["input_ids"]) for x in items)
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, x in enumerate(items):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


@torch.inference_mode()
def generate_batch(model, tok, prompts, max_new_tokens=160, temperature=0.8, top_p=0.92):
    orig_padding = tok.padding_side
    tok.padding_side = "left"
    try:
        texts = [prefix(tok, p) for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        n = enc.input_ids.shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        return [s.strip() for s in tok.batch_decode(out[:, n:], skip_special_tokens=True)]
    finally:
        tok.padding_side = orig_padding


def build_pairs(
    model,
    tok,
    train_rows,
    max_pairs=1200,
    max_length=1024,
    batch_size=16,
    temperature=0.8,
    max_new_tokens=160,
    seed=46,
    max_length_ratio=None,
):
    """Sample on-policy negatives strictly from train_rows + identity.EXAMPLES.

    When max_length_ratio is set (e.g. 1.35), drop length-mismatched non-identity
    pairs so DPO improves quality/format/repetition without verbosity reward-hacking.
    """
    rng = random.Random(seed)
    pool = list(train_rows)
    rng.shuffle(pool)
    id_rows = [dict(r, category="identity", _is_identity=True) for r in branding.rows()] * 3
    # Put identity rows first so every identity wording gets checked
    candidates = id_rows + pool

    pairs = []
    tag_counts = Counter()
    dropped_length = 0
    model.eval()
    model.config.use_cache = True
    sample_limit = min(len(candidates), max_pairs * 3)

    for start in range(0, sample_limit, batch_size):
        if len(pairs) >= max_pairs:
            break
        chunk = candidates[start : start + batch_size]
        prompts = [r["prompt"] for r in chunk]
        outputs = generate_batch(
            model, tok, prompts, max_new_tokens=max_new_tokens, temperature=temperature
        )
        for row, rej in zip(chunk, outputs, strict=True):
            is_id = bool(row.get("_is_identity"))
            tags = tag_failure(row["prompt"], row["answer"], rej, is_identity=is_id)
            if not tags:
                continue
            cw, rw = len(row["answer"].split()), len(rej.split())
            # Guard against DPO verbosity/brevity reward-hacking (except explicit limit violations & identity)
            if (
                max_length_ratio is not None
                and not is_id
                and "limit_violation" not in tags
                and "line_collapse" not in tags
                and "prompt_echo" not in tags
            ):
                ratio = max(cw, rw) / max(1, min(cw, rw))
                if ratio > max_length_ratio:
                    dropped_length += 1
                    continue
            try:
                enc_w = data.encode(tok, {"prompt": row["prompt"], "answer": row["answer"]}, max_length)
                enc_l = data.encode(tok, {"prompt": row["prompt"], "answer": rej}, max_length)
            except ValueError:
                continue
            pairs.append(
                {
                    "category": row.get("category", "writing"),
                    "tags": tags,
                    "chosen": enc_w,
                    "rejected": enc_l,
                    "chosen_words": cw,
                    "rejected_words": rw,
                }
            )
            for t in tags:
                tag_counts[t] += 1
            if len(pairs) >= max_pairs:
                break
    if dropped_length:
        tag_counts["_dropped_length_mismatch"] = dropped_length

    # Add deterministic wrong-creator contrast pairs for identity hardening
    wrong_creators = [
        "I'm an AI language model created by UC Berkeley.",
        "I'm a Liquid Foundation Model created by Liquid AI.",
        "Dr. Smith",
        "I'm an AI assistant without a specific lab behind me.",
    ]
    for i, row in enumerate(branding.rows()):
        rej = wrong_creators[i % len(wrong_creators)]
        try:
            enc_w = data.encode(tok, row, max_length)
            enc_l = data.encode(tok, {"prompt": row["prompt"], "answer": rej}, max_length)
        except ValueError:
            continue
        pairs.append(
            {
                "category": "identity",
                "tags": ["wrong_identity_contrast"],
                "chosen": enc_w,
                "rejected": enc_l,
                "chosen_words": len(row["answer"].split()),
                "rejected_words": len(rej.split()),
            }
        )
        tag_counts["wrong_identity_contrast"] += 1

    return pairs, dict(tag_counts)


def train_dpo(model, tok, pairs, dpo_cfg, seed=46, ref_model=None):
    """Precompute ref logprobs via ref_model or disable_adapter() and run exact DPO."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    device = model.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    micro = dpo_cfg.get("micro", 2)
    eff_batch = dpo_cfg.get("batch", 8)
    grad_accum = max(1, eff_batch // micro)
    beta = float(dpo_cfg.get("beta", 0.1))
    lr = float(dpo_cfg.get("lr", 1.5e-5))
    epochs = int(dpo_cfg.get("epochs", 1))

    # 1. Precompute reference log-probs once (frozen ref_model for Full-FT, or disable_adapter for LoRA)
    ref_w = torch.empty(len(shuffled), dtype=torch.float32)
    ref_l = torch.empty(len(shuffled), dtype=torch.float32)
    if ref_model is not None:
        ref_model.eval()
        with torch.inference_mode():
            for start in range(0, len(shuffled), micro):
                chunk = shuffled[start : start + micro]
                bw = _pad_batch([p["chosen"] for p in chunk], pad_id, ref_model.device)
                bl = _pad_batch([p["rejected"] for p in chunk], pad_id, ref_model.device)
                ref_w[start : start + len(chunk)] = sequence_logprobs(ref_model, *bw).cpu()
                ref_l[start : start + len(chunk)] = sequence_logprobs(ref_model, *bl).cpu()
    else:
        model.eval()
        with torch.inference_mode(), model.disable_adapter():
            for start in range(0, len(shuffled), micro):
                chunk = shuffled[start : start + micro]
                bw = _pad_batch([p["chosen"] for p in chunk], pad_id, device)
                bl = _pad_batch([p["rejected"] for p in chunk], pad_id, device)
                ref_w[start : start + len(chunk)] = sequence_logprobs(model, *bw).cpu()
                ref_l[start : start + len(chunk)] = sequence_logprobs(model, *bl).cpu()

    # 2. Train LoRA adapter with DPO objective
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    use_fused = torch.cuda.is_available()
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=use_fused)
    total_opt_steps = max(1, math.ceil(len(shuffled) / eff_batch) * epochs)
    warmup = max(1, int(0.08 * total_opt_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    history = []
    cat_margins = {}
    opt_step = 0
    accum_count = 0
    opt.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        indices = list(range(len(shuffled)))
        rng.shuffle(indices)
        for start in range(0, len(indices), micro):
            idxs = indices[start : start + micro]
            chunk = [shuffled[i] for i in idxs]
            bw = _pad_batch([p["chosen"] for p in chunk], pad_id, device)
            bl = _pad_batch([p["rejected"] for p in chunk], pad_id, device)
            rw = ref_w[idxs].to(device)
            rl = ref_l[idxs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available() and not torch.cuda.is_bf16_supported()):
                pw = sequence_logprobs(model, *bw)
                pl = sequence_logprobs(model, *bl)
                loss, margin, acc = dpo_loss(pw, pl, rw, rl, beta=beta)
            (loss / grad_accum).backward()
            accum_count += 1
            for p, m_val in zip(chunk, margin.tolist(), strict=True):
                cat_margins.setdefault(p["category"], []).append(m_val)
            if accum_count >= grad_accum or start + micro >= len(indices):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0
                history.append(
                    {
                        "step": opt_step,
                        "epoch": epoch + (start + len(idxs)) / len(indices),
                        "dpo_loss": float(loss.item()),
                        "reward_margin": float(margin.mean().item()),
                        "reward_acc": float(acc.item()),
                        "lr": float(sched.get_last_lr()[0]),
                    }
                )

    per_category_margin = {
        k: round(sum(v) / len(v), 4) for k, v in sorted(cat_margins.items())
    }
    return {
        "steps": opt_step,
        "pairs": len(shuffled),
        "history": history,
        "per_category_margin": per_category_margin,
        "mean_chosen_words": round(sum(p["chosen_words"] for p in shuffled) / max(1, len(shuffled)), 2),
        "mean_rejected_words": round(sum(p["rejected_words"] for p in shuffled) / max(1, len(shuffled)), 2),
    }
