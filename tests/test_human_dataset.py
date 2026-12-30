import json

from scripts.build_publishable_human_dataset import build_all, format_audit_report


def test_build_publishable_local_only(tmp_path):
    stats = build_all(tmp_path, include_hub=False, include_nc=False)
    assert stats["permissive"]["total"] >= 60
    cmds = stats["permissive"]["commands"]
    assert "/human /edit" in cmds
    assert "/human /keep" in cmds
    assert "/audit" in cmds
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / "manifest.json").is_file()
    rows = [
        json.loads(ln)
        for sp in ("train", "validation", "test")
        for ln in (tmp_path / "permissive" / f"{sp}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == stats["permissive"]["total"]
    assert all(r["commercial_ok"] is True for r in rows)
    assert all(r["prompt"].startswith(("/human ", "/audit ")) for r in rows)


def test_format_audit_report():
    clean = format_audit_report("We opened at seven. By nine, every rye loaf was gone.")
    assert clean.startswith("Clean style:")
    slop = format_audit_report(
        "In conclusion, let's dive into this vibrant tapestry of innovation."
    )
    assert "cliche_words" in slop
    assert "meta_commentary" in slop


def test_build_300k_local_only(tmp_path):
    from scripts.build_human_style_300k import build_300k

    stats = build_300k(tmp_path, include_hub=False)
    assert stats["total_rows"] >= 60
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / "manifest.json").is_file()
    assert list((tmp_path / "data" / "train").glob("*.parquet"))
