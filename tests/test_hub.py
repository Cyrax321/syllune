from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import hub
from src.session import save


def test_private_upload(tmp_path, monkeypatch):
    api = Mock()
    monkeypatch.setattr(hub, "HfApi", lambda **kwargs: api)
    api.whoami.return_value = {"name": "research"}
    with pytest.raises(FileNotFoundError):
        hub.upload(tmp_path, "test")
    api.create_repo.assert_not_called()
    for name in hub.FILES:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("test")
    (tmp_path / "adapter" / "training_args.bin").write_text("excluded")
    license_file = tmp_path / "license"
    license_file.write_text("license")
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **kw: license_file)
    identity = {
        "sha": "sha",
        "data": {"version": "trial"},
        "config": {"models": {"instruction": ["LiquidAI/LFM2.5-230M", "rev"]}},
    }
    save(tmp_path / "run.json", identity)
    save(
        tmp_path / "training.json",
        {"identity": identity, "scores": {"tuned": {"count": 17}}},
    )
    save(
        tmp_path / "export.json",
        {"merged": {"answer": "result"}, "files": hub.seal(tmp_path)},
    )
    info = SimpleNamespace(private=False, siblings=[], sha="initial")
    api.model_info.return_value = info
    with pytest.raises(RuntimeError, match="non-private"):
        hub.upload(tmp_path, "test")
    info.private = True
    info.siblings = [SimpleNamespace(rfilename="other")]
    with pytest.raises(FileExistsError):
        hub.upload(tmp_path, "test")
    api.upload_folder.assert_not_called()
    info.siblings = []

    def upload(**kw):
        stage = Path(kw["folder_path"])
        files = {
            p.relative_to(stage).as_posix(): p.stat().st_size
            for p in stage.rglob("*")
            if p.is_file()
        }
        assert set(files) == set(hub.FILES.values()) | {"README.md", "LICENSE"}
        info.siblings = [SimpleNamespace(rfilename=k, size=v) for k, v in files.items()]
        return SimpleNamespace(oid="abc")

    api.upload_folder.side_effect = upload
    assert hub.upload(tmp_path, "test")["repo"] == "research/Syllune-1-Write"
    assert api.create_repo.call_args.kwargs["private"]
    (tmp_path / "merged" / "model.safetensors").write_text("changed")
    info.siblings = []
    with pytest.raises(ValueError, match="changed"):
        hub.upload(tmp_path, "test")
