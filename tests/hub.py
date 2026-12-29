"""End-to-end download, selection and tokenization test. No training."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from transformers import AutoTokenizer

from src import corpus, data

cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
name, rev = cfg["models"]["instruction"]
tok = AutoTokenizer.from_pretrained(
    sys.argv[1] if len(sys.argv) > 1 else name, revision=rev
)
with TemporaryDirectory() as d:
    source = corpus.acquire(cfg["dataset"], Path(d), Path(d))
    splits, manifest = data.prepare(source, cfg["dataset"], cfg["seed"])
    print(manifest)
    assert manifest["counts"] == {"train": 260, "validation": 30, "test": 30}
    assert len({r["category"] for r in splits["train"]}) == 10
    for split, rows in splits.items():
        print(split, max(len(data.encode(tok, r, 256)["labels"]) for r in rows))
