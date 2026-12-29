import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def load(pair, device="cpu", token=None):
    name, rev = pair
    kw = {"revision": rev, "token": token, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(name, **kw)
    dtype = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = (
        AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw).to(device).eval()
    )
    assert model.config.model_type == "lfm2"
    return model, tok


def prefix(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )


@torch.inference_mode()
def generate(model, tok, prompt, base=False, limit=96):
    text = tok.bos_token + prompt + "\nResponse:\n" if base else prefix(tok, prompt)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    config = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    start = time.perf_counter()
    ids = model.generate(**inputs, generation_config=config)[
        0, inputs.input_ids.shape[1] :
    ].tolist()
    seconds = time.perf_counter() - start
    return {
        "answer": tok.decode(ids, skip_special_tokens=True).strip(),
        "tokens": len(ids),
        "seconds": seconds,
        "ended": ids[-1] == tok.eos_token_id,
    }


@torch.inference_mode()
def write(model, tok, brief, variations=1, limit=160, seed=42):
    """Pass the user's entire writing request through the same chat template as SFT."""
    if (
        not brief.strip()
        or "<|" in brief
        or not 1 <= variations <= 5
        or not 1 <= limit <= 512
    ):
        raise ValueError(
            "Use a plain writing brief, 1–5 drafts and 1–512 output tokens."
        )
    batch = tok(prefix(tok, brief), add_special_tokens=False, return_tensors="pt").to(
        model.device
    )
    n = batch.input_ids.shape[1]
    if n > 2048:
        raise ValueError("Shorten the brief to 2048 tokens for this pilot.")
    torch.manual_seed(seed)
    cfg = GenerationConfig(
        do_sample=True,
        temperature=0.75,
        top_p=0.9,
        repetition_penalty=1.07,
        max_new_tokens=limit,
        num_return_sequences=variations,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    # Screen the interactive drafts only. Benchmarking always uses raw generation.
    accepted = []
    for _ in range(3):
        outputs = model.eval().generate(**batch, generation_config=cfg)
        for text in tok.batch_decode(outputs[:, n:], skip_special_tokens=True):
            text = text.strip()
            if text not in accepted and meets_limits(brief, text):
                accepted.append(text)
                if len(accepted) == variations:
                    return accepted
    return accepted


def meets_limits(brief, text):
    if not text:
        return False
    if (
        re.search(r"\b(no|without|avoid) (?:any )?hashtags?\b", brief, re.IGNORECASE)
        and "#" in text
    ):
        return False
    match = re.search(
        r"\b(under|fewer than|at most|up to|no more than) (\d+) (words?|characters?)\b",
        brief,
        re.IGNORECASE,
    )
    if not match:
        return True
    size = len(text.split()) if match[3].lower().startswith("word") else len(text)
    return (
        size < int(match[2])
        if match[1].lower() in ("under", "fewer than")
        else size <= int(match[2])
    )
