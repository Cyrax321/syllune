import gc

import torch
from peft import PeftModel

from .hub import seal
from .identity import PROBES, matches
from .inference import generate, load
from .session import save
from .training import disable_incompatible_torchao


def export(root, pair, token, prompt):
    """Use CPU FP32 to merge and verify serialization independently of trainer precision."""
    gc.collect()
    torch.cuda.empty_cache()
    m, t = load(pair, token=token)
    disable_incompatible_torchao(m)
    a = PeftModel.from_pretrained(m, root / "adapter").eval()
    example = generate(a, t, prompt, limit=32)
    merged = a.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    before = generate(merged, t, prompt, limit=32)
    dest = root / "merged"
    dest.mkdir(exist_ok=True)
    merged.save_pretrained(dest, safe_serialization=True)
    t.save_pretrained(dest)
    del m, a, merged
    gc.collect()
    m, t = load((str(dest), None))
    after = generate(m, t, prompt, limit=32)
    if before["answer"] != after["answer"] or not after["answer"]:
        raise RuntimeError("Merged model reload check failed")
    info = {
        "prompt": prompt,
        "adapter": example,
        "merged": after,
        "same_text": example["answer"] == after["answer"],
    }
    info["identity_probes"] = [
        {"prompt": question, "answer": answer, "pass": matches(answer)}
        for question in PROBES
        for answer in [generate(m, t, question, limit=48)["answer"]]
    ]
    info["files"] = seal(root)
    save(root / "export.json", info)
    return info
