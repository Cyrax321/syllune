"""End-to-end download, selection and tokenization test. No training."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from transformers import AutoTokenizer

from src import corpus, data, quality

cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
name, rev = cfg["models"]["instruction"]
tok = AutoTokenizer.from_pretrained(
    sys.argv[1] if len(sys.argv) > 1 else name, revision=rev
)
with TemporaryDirectory() as d:
    source = corpus.acquire(cfg["dataset"], Path(d), Path(d))
    splits, manifest = data.prepare(
        source,
        cfg["dataset"],
        cfg["seed"],
        quality.reserved_text(quality.grammar_cases()),
    )
    print(manifest)
    assert manifest["counts"] == {"train": 1003, "validation": 121, "test": 128}
    assert len({r["category"] for r in splits["train"]}) == 21
    for split, rows in splits.items():
        print(split, max(len(data.encode(tok, r, 256)["labels"]) for r in rows))
