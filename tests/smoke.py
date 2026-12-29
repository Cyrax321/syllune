"""Optional local CPU integration test with frozen weights. No optimization."""

import sys
import tempfile
from pathlib import Path

import torch
import yaml
from transformers import DataCollatorForSeq2Seq

from src.data import encode, prepare, seed_file
from src.export import export
from src.inference import load
from src.training import adapter

torch.set_num_threads(4)
cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
pair = (sys.argv[1], None) if len(sys.argv) > 1 else cfg["models"]["instruction"]
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    splits, manifest = prepare(
        seed_file(Path("data/seed.tsv"), root / "seed.jsonl"), "seed-v1", 42
    )
    m, t = load(pair)
    a = adapter(m, cfg)
    rows = [encode(t, r, 256) for split in splits.values() for r in split]
    batch = DataCollatorForSeq2Seq(t)(rows[:2])
    with torch.inference_mode():
        loss = a.eval()(**batch).loss.item()
        assert 0 < loss < 100
        print(len(rows), loss)
    a.save_pretrained(root / "adapter")
    del m, a
    print(export(root, pair, None, "Write one warm caption for a rainy morning."))
