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
