import json
import platform
import shutil
from importlib.metadata import version

import psutil
import torch


def runtime():
    gpu = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "frameworks": {
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "accelerate",
                "peft",
                "PyYAML",
                "tokenizers",
                "huggingface-hub",
                "pyarrow",
                "harper-py",
            )
        },
        "gpu": torch.cuda.get_device_name() if gpu else None,
        "cuda": torch.version.cuda,
        "free_vram": torch.cuda.mem_get_info()[0] / 2**30 if gpu else 0,
        "ram": psutil.virtual_memory().available / 2**30,
        "disk": shutil.disk_usage(".").free / 2**30,
    }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)
    if json.loads(path.read_text()) != data:
        raise OSError("Persistent readback failed")


def lock(root, record):
    root.mkdir(parents=True, exist_ok=True)
    p = root / "run.json"
    if p.exists() and json.loads(p.read_text()) != record:
        raise RuntimeError(
            "Run identity changed. Choose a new experiment name or restore the original configuration."
        )
    save(p, record)


def blind(root, a, b):
    import secrets

    key = []
    forms = []
    for x, y in zip(a, b, strict=True):
        assert x["prompt"] == y["prompt"]
        swap = secrets.randbelow(2)
        key.append([x["id"], "AB"[swap]])
        forms.append(
            {
                "id": x["id"],
                "prompt": x["prompt"],
                "A": [x, y][swap]["answer"],
                "B": [y, x][swap]["answer"],
                "winner": "",
                "naturalness": "",
                "grammar": "",
                "fact_preservation": "",
                "comments": "",
            }
        )
    if (root / "blind.json").exists():
        raise FileExistsError("Review sheet already exists")
    save(root / "key-private.json", key)
    save(root / "blind.json", forms)
