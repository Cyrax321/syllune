"""Batch the screening pass on CPU. Use separate output folders per run."""

import json
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import GenerationConfig

from .benchmark import cases, metrics, summary
from .inference import load, prefix


@torch.inference_mode()
def screen(model, tok, name, path, limit, batch=16):
    tok.padding_side = "left"
    rows = []
    path.mkdir(exist_ok=True, parents=True)
    cfg = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    prompts = list(cases())
    for i in range(0, len(prompts), batch):
        block = prompts[i : i + batch]
        dest = path / f"{i}.json"
        if not dest.exists():
            texts = [
                tok.bos_token + c["prompt"] + "\nResponse:\n"
                if name == "base"
                else prefix(tok, c["prompt"])
                for c in block
            ]
            inputs = tok(
                texts, add_special_tokens=False, return_tensors="pt", padding=True
            )
            start = time.perf_counter()
            outputs = model.generate(**inputs, generation_config=cfg)[
                :, inputs.input_ids.shape[1] :
            ].tolist()
            elapsed = time.perf_counter() - start
            result = []
            for case, ids in zip(block, outputs, strict=True):
                ended = tok.eos_token_id in ids
                if ended:
                    ids = ids[: ids.index(tok.eos_token_id) + 1]
                row = dict(
                    **case,
                    answer=tok.decode(ids, skip_special_tokens=True).strip(),
                    tokens=len(ids),
                    ended=ended,
                    seconds=elapsed / len(block),
                )
                result.append({**row, **metrics(row)})
            dest.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            print(name, i, elapsed, flush=True)
        rows.extend(json.loads(dest.read_text()))
    assert [r["prompt"] for r in rows] == [c["prompt"] for c in prompts]
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    for name in ("base", "instruction"):
        pair = (
            cfg["models"][name]
            if len(sys.argv) == 1
            else (sys.argv[1] + ("-Base" if name == "base" else ""), None)
        )
        m, t = load(pair)
        print(
            name,
            summary(
                screen(
                    m, t, name, Path("outputs/batch-v2") / name, cfg["max_new_tokens"]
                )
            ),
            flush=True,
        )
        del m
