"""Mirror only a verified export into a private personal model repository."""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from .identity import CREATOR, HUB_NAME, NAME
from .session import save

FILES = {
    "merged/model.safetensors": "model.safetensors",
    "merged/config.json": "config.json",
    "merged/generation_config.json": "generation_config.json",
    "merged/tokenizer.json": "tokenizer.json",
    "merged/tokenizer_config.json": "tokenizer_config.json",
    "merged/chat_template.jinja": "chat_template.jinja",
    "adapter/adapter_config.json": "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors": "adapter/adapter_model.safetensors",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(root):
    hashes = {}
    for name in FILES:
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
            raise ValueError(f"Missing or invalid export file: {name}")
        hashes[name] = checksum(path)
    return hashes


def prepare_destination(token, name=HUB_NAME):
    if not token or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", name):
        raise ValueError("Use a personal model name and a fresh HF_TOKEN.")
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(repo)
    if info.private is not True:
        raise RuntimeError("Refusing upload to a non-private repository.")
    if {file.rfilename for file in info.siblings} - {".gitattributes"}:
        raise FileExistsError(
            "Destination already contains files. Choose a new model name."
        )
    return api, repo, info


def upload(root, token, name=HUB_NAME):
    identity = json.loads((root / "run.json").read_text())
    training = json.loads((root / "training.json").read_text())
    receipt = json.loads((root / "export.json").read_text())
    if (
        training.get("identity") != identity
        or not training.get("scores", {}).get("tuned")
        or not receipt.get("merged", {}).get("answer")
        or not receipt.get("files")
    ):
        raise ValueError("Finish training, evaluation and verified export first.")
    model, rev = identity["config"]["models"]["instruction"]
    if model != "LiquidAI/LFM2.5-230M":
        raise ValueError("Check license and model card before changing the parent.")
    api, repo, info = prepare_destination(token, name)
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        for src, dest in FILES.items():
            target = stage / dest
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(root / src, target)
            if checksum(target) != receipt["files"][src]:
                raise ValueError(f"Export changed after verification: {src}")
        shutil.copyfile(
            hf_hub_download(model, "LICENSE", revision=rev, token=False),
            stage / "LICENSE",
        )
        (stage / "README.md").write_text(f"""---
library_name: transformers
base_model: {model}
license: other
pipeline_tag: text-generation
model_name: {NAME}
---
# {NAME}

A writing model made by {CREATOR}.

Private noncommercial research checkpoint. Do not redistribute.
The original Liquid AI model at revision {rev} was modified with LoRA supervised fine-tuning.
The root contains merged weights and the tokenizer. The adapter folder contains the separate PEFT weights.
Code revision {identity["sha"]}. Training corpus {identity["data"]["version"]}.
The upstream Liquid AI model license is included. Dataset terms also apply.
Keep the source credits stored with the private Drive experiment.
Review generated facts, grammar, numbers and citations before use.
""")
        commit = api.upload_folder(
            folder_path=stage,
            repo_id=repo,
            repo_type="model",
            parent_commit=info.sha,
            commit_message="Save verified Syllune export",
        )
        remote = api.model_info(repo, revision=commit.oid, files_metadata=True)
        sizes = {s.rfilename: s.size for s in remote.siblings}
        if remote.private is not True or any(
            sizes.get(p.relative_to(stage).as_posix()) != p.stat().st_size
            for p in stage.rglob("*")
            if p.is_file()
        ):
            raise RuntimeError(
                "Remote file verification failed. Inspect the private repository."
            )
    result = {
        "repo": repo,
        "commit": commit.oid,
        "url": f"https://huggingface.co/{repo}/tree/{commit.oid}",
    }
    save(root / "hub.json", result)
    return result
