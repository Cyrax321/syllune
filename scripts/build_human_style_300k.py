"""Build Syllune Human Style 300K — a publishable, permissively licensed, multi-command dataset.

All sources are permissive (MIT, CC0-1.0, Public Domain, Apache-2.0, CC-BY-3.0/4.0,
CC-BY-SA-3.0/4.0) with zero Quora/Reddit sources. Designed for Colab (streams large
corpora and writes Parquet shards + auto-generated Dataset Card directly to Drive).

Commands:
  /human          Natural anti-slop human prose & reviewed answers
  /human /edit    Minimal effective rewrite (MIT editorial skill pairs)
  /human /keep    Preserve already-good human text without over-editing
  /human /story   Vivid human fiction & 5-sentence narratives (ROCStories + Gutenberg)
  /human /poem    Public-domain poetry (CC0 + Gutenberg poetry)
  /human /summary Faithful compression & summarization (Dolly-15k)
  /human /plain   Meaning-preserving simplification & paraphrase (WikiAuto + ASSET + PAWS)
  /audit          Transparent rule-based anti-slop audit

Usage (Colab):
    python scripts/build_human_style_300k.py /content/drive/MyDrive/syllune/datasets/syllune-human-style-300k
"""

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_publishable_human_dataset import (
    ARCHAIC_RE,
    BAD_RE,
    clean,
    format_audit_report,
    has_new_numbers,
)
from src import style

SKIP_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, LookupError, ImportError)

TARGETS = {
    "wiki_auto": 120_000,
    "asset": 5_000,
    "paws": 22_000,
    "rocstories": 80_000,
    "gutenberg_fiction": 100_000,
    "poetry_greats": 4_000,
    "gutenberg_poetry": 40_000,
    "dolly": 5_000,
    "oasst1": 8_000,
}


def _detok(text):
    t = clean(text)
    t = re.sub(r"\s+([,.;:!?%)\]])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    t = re.sub(r"\s+('\w+)\b", r"\1", t)
    t = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', t)
    return t


CMD_TO_MODE = {
    "/human": "general",
    "/human /edit": "edit",
    "/human /keep": "keep",
    "/human /story": "story",
    "/human /poem": "poem",
    "/human /summary": "summary",
    "/human /plain": "plain",
    "/audit": "audit",
}


def make_row(rid, cmd, body, answer, family, source, lic, rejected="", fact_safe=True):
    inst = clean(body)
    a = clean(answer)
    p = f"{cmd} {inst}".strip()
    st = style.audit(a)
    return {
        "instruction": inst,
        "response": a,
        "mode": CMD_TO_MODE.get(cmd, "general"),
        "command": cmd,
        "prompt": p,
        "answer": a,
        "chosen": a,
        "rejected": clean(rejected) if rejected else "",
        "id": rid,
        "family": family,
        "source": source,
        "license": lic,
        "fact_safe": bool(fact_safe),
        "language": "en",
        "style_clean": bool(st["is_clean_human_style"]),
        "slop_hits": len(st["slop_hits"]),
        "sentence_len_std": float(st["sentence_len_std"]),
        "words": int(st["words"]),
    }


def write_parquet_shards(rows, out_dir, shard_size=50_000):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for idx in range(0, len(rows), shard_size):
        chunk = rows[idx : idx + shard_size]
        fp = out_dir / f"part-{idx // shard_size:04d}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk), fp, compression="zstd")
        files.append({"file": fp.name, "rows": len(chunk), "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()[:16]})
    return files


def write_card(out_dir, stats):
    card = f"""---
license: other
language:
- en
task_categories:
- text-generation
- summarization
pretty_name: InkWell-SFT-368K
tags:
- creative-writing
- paraphrasing
- simplification
- anti-slop
- style-control
- sft
- dpo
---

# InkWell-SFT-368K

Large-scale, permissively licensed, plain-SFT and command-controlled English writing dataset for training natural, vivid, cliché-free prose, faithful paraphrasing/simplification, creative fiction/poetry, and transparent style auditing. Made by Under Research Labs.

## Purpose & Scope

Built strictly for **editorial writing craft, creative writing quality, clarity, and factual preservation**. It is **not** designed or benchmarked to evade AI detectors or academic integrity systems. All sources use permissive open licenses (MIT, CC0-1.0, Public Domain, Apache-2.0, CC-BY-4.0, CC-BY-SA-3.0/4.0) with **no Quora or Reddit data**.

## Columns

- `instruction` / `response` / `mode` — plain SFT columns (no command prefix)
- `command` / `prompt` — optional `/human` mode-triggered format
- `chosen` / `rejected` — DPO preference columns (populated on MIT editorial rewrite rows)
- `source`, `license`, `family`, `id`, `language`, `fact_safe` — provenance & safety
- `style_clean`, `slop_hits`, `sentence_len_std`, `words` — deterministic style-audit stats

## Summary Statistics

```json
{json.dumps(stats, indent=2)}
```

## Sources & Licenses

| Source | License | Role |
| --- | --- | --- |
| `blader/humanizer`, `hardikpandya/stop-slop`, `petergyang/no-ai-slop`, `conorbronsdon/avoid-ai-writing` | MIT | Gold `/human /edit`, `/human /keep`, and `/audit` pairs |
| `GEM/wiki_auto_asset_turk` | CC-BY-SA-3.0 (WikiAuto) | Plain-English sentence simplification (`/human /plain`) |
| `facebook/asset` | CC-BY-SA-4.0 | Multi-reference human simplification (`/human /plain`) |
| `google-research-datasets/paws` (`label == 1`) | CC0-1.0 | Meaning-preserving human paraphrases (`/human /plain`) |
| `mintujupally/ROCStories` | CC-BY-4.0 | Human 5-sentence short stories (`/human /story`) |
| `Despina/project_gutenberg` | Public Domain | Non-archaic fiction chunks (`/human /story`) |
| `yoonholee/poetry-greats-public-domain` & `biglam/gutenberg-poetry-corpus` | CC0-1.0 / PD | Poetry imagery & rhythm (`/human /poem`) |
| `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | Human creative writing, brainstorming & summaries |
| `OpenAssistant/oasst1` | Apache-2.0 | Reviewed, rank-0, non-synthetic human English turns |
"""
    (out_dir / "README.md").write_text(card)


def build_300k(out_dir, seed=46, include_hub=True, limits=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = {**TARGETS, **(limits or {})}
    rng = random.Random(seed)
    seen = set()
    rows = []
    source_counts = Counter()

    def push(row):
        if row["words"] < 5 or not row["style_clean"]:
            return False
        sig = hashlib.blake2b(
            (row["command"] + "|" + row["answer"].casefold()).encode(), digest_size=12
        ).digest()
        if sig in seen:
            return False
        seen.add(sig)
        rows.append(row)
        source_counts[row["source"]] += 1
        return True

    # 1. Gold MIT editorial pairs + /audit examples
    for p in style.load_style_pairs(strict_facts=False, include_preserve=True):
        cmd = "/human /keep" if p["kind"] == "preserve" else "/human /edit"
        body = p["rejected"]
        # Always retain gold MIT pairs even if short
        r = make_row(
            p["id"], cmd, body, p["chosen"],
            f"mit-{p['id']}", p["source"], "MIT",
            rejected=body if p["kind"] != "preserve" else "",
            fact_safe=p.get("fact_safe", True),
        )
        rows.append(r)
        source_counts[r["source"]] += 1
        if p["kind"] == "rewrite" and len(body.split()) >= 5:
            rep = format_audit_report(body)
            if rep.startswith("Style issues found"):
                ar = make_row(
                    f"audit-{p['id']}", "/audit", body, rep,
                    f"mit-{p['id']}", f"{p['source']}+syllune-style", "MIT",
                )
                rows.append(ar)
                source_counts[ar["source"]] += 1

    if include_hub:
        from datasets import load_dataset

        # 2. GEM WikiAuto (CC-BY-SA-3.0, Parquet on main, 483,801 train rows)
        try:
            print("Streaming GEM/wiki_auto_asset_turk...", flush=True)
            ds = load_dataset("GEM/wiki_auto_asset_turk", "wiki_auto_asset_turk", split="train", streaming=True)
            n = 0
            for i, r in enumerate(ds):
                if n >= caps["wiki_auto"]:
                    break
                src_t = _detok(r.get("source") or "")
                tgt_t = _detok(r.get("target") or "")
                if not src_t or not tgt_t or src_t.casefold() == tgt_t.casefold():
                    continue
                if BAD_RE.search(src_t) or BAD_RE.search(tgt_t) or not (8 <= len(tgt_t.split()) <= 70):
                    continue
                if push(make_row(
                    f"wa-{i}", "/human /plain",
                    f"Rewrite in clearer, simpler English without losing meaning:\n{src_t}",
                    tgt_t, f"wa-{i}", "GEM/wiki_auto_asset_turk", "CC-BY-SA-3.0",
                    fact_safe=not has_new_numbers(src_t, tgt_t),
                )):
                    n += 1
            print(f"  wiki_auto: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  wiki_auto skipped:", type(e).__name__, e, flush=True)

        # 3. ASSET (CC-BY-SA-4.0) — multi-reference human simplifications
        try:
            print("Loading facebook/asset...", flush=True)
            n = 0
            for sp in ("validation", "test"):
                ds = load_dataset("facebook/asset", "simplification", split=sp)
                for i, r in enumerate(ds):
                    if n >= caps["asset"]:
                        break
                    src_t = clean(r.get("original", ""))
                    for j, simp in enumerate((r.get("simplifications") or [])[:2]):
                        tgt_t = clean(simp)
                        if not src_t or not tgt_t or src_t.casefold() == tgt_t.casefold() or BAD_RE.search(tgt_t):
                            continue
                        if push(make_row(
                            f"asset-{sp}-{i}-{j}", "/human /plain",
                            f"Simplify clearly while preserving all facts:\n{src_t}",
                            tgt_t, f"asset-{sp}-{i}", "facebook/asset", "CC-BY-SA-4.0",
                            fact_safe=not has_new_numbers(src_t, tgt_t),
                        )):
                            n += 1
            print(f"  asset: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  asset skipped:", type(e).__name__, e, flush=True)

        # 4. PAWS Wikipedia (CC0-1.0, label==1) — all positive paraphrases
        try:
            print("Loading google-research-datasets/paws...", flush=True)
            ds = load_dataset("google-research-datasets/paws", "labeled_final", split="train")
            n = 0
            for i, r in enumerate(ds):
                if n >= caps["paws"]:
                    break
                if r.get("label") != 1:
                    continue
                s1, s2 = clean(r.get("sentence1", "")), clean(r.get("sentence2", ""))
                if not (8 <= len(s2.split()) <= 70) or s1.casefold() == s2.casefold():
                    continue
                if BAD_RE.search(s1) or BAD_RE.search(s2):
                    continue
                if push(make_row(
                    f"paws-{i}", "/human /plain",
                    f"Paraphrase without changing any fact or relation:\n{s1}",
                    s2, f"paws-{i}", "google-research-datasets/paws", "CC0-1.0",
                    fact_safe=not has_new_numbers(s1, s2),
                )):
                    n += 1
            print(f"  paws: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  paws skipped:", type(e).__name__, e, flush=True)

        # 5. ROCStories (CC-BY-4.0) — up to 85K human 5-sentence stories
        try:
            print("Loading mintujupally/ROCStories...", flush=True)
            ds = load_dataset("mintujupally/ROCStories", split="train")
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            prompts = [
                "Write a vivid five-sentence story from this opening:",
                "Tell a complete short scene with a clear turn and ending. Start from:",
                "Write a crisp, natural narrative in five sentences based on:",
            ]
            n = 0
            for i in idxs:
                if n >= caps["rocstories"]:
                    break
                r = ds[i]
                story = clean(r.get("text") or " ".join(str(r.get(f"sentence{k}", "")) for k in range(1, 6)))
                if BAD_RE.search(story) or not (20 <= len(story.split()) <= 150):
                    continue
                sents = re.split(r"(?<=[.!?])\s+", story)
                if len(sents) < 4:
                    continue
                if push(make_row(
                    f"roc-{i}", "/human /story",
                    f"{prompts[n % len(prompts)]} {sents[0]}",
                    story, f"roc-{i}", "mintujupally/ROCStories", "CC-BY-4.0",
                )):
                    n += 1
            print(f"  rocstories: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  rocstories skipped:", type(e).__name__, e, flush=True)

        # 6. Project Gutenberg Fiction (Public Domain, streamed) — up to 65K chunks
        try:
            print("Streaming Despina/project_gutenberg...", flush=True)
            ds = load_dataset("Despina/project_gutenberg", "fiction_books_in_chunks", split="train", streaming=True)
            n = 0
            for idx, r in enumerate(ds):
                if n >= caps["gutenberg_fiction"] or idx > caps["gutenberg_fiction"] * 6:
                    break
                txt = clean(r.get("text") or r.get("chunk") or "")
                if BAD_RE.search(txt) or ARCHAIC_RE.search(txt) or "gutenberg" in txt.lower():
                    continue
                if not (40 <= len(txt.split()) <= 200):
                    continue
                sents = re.split(r"(?<=[.!?])\s+", txt)
                if len(sents) < 3:
                    continue
                rest = " ".join(sents[1:])
                if push(make_row(
                    f"guten-{idx}", "/human /story",
                    f"Continue this fictional scene in vivid, natural prose. Start from: {sents[0]}",
                    rest, f"guten-{hashlib.md5(txt[:60].encode()).hexdigest()[:10]}",
                    "Despina/project_gutenberg", "Public Domain",
                )):
                    n += 1
            print(f"  gutenberg_fiction: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  gutenberg_fiction skipped:", type(e).__name__, e, flush=True)

        # 7. Public-domain poetry (CC0-1.0)
        try:
            print("Loading yoonholee/poetry-greats-public-domain...", flush=True)
            ds = load_dataset("yoonholee/poetry-greats-public-domain", split="train")
            n = 0
            for i, r in enumerate(ds):
                if n >= caps["poetry_greats"]:
                    break
                poem = clean(r.get("poem_text", ""))
                title = clean(r.get("poem_title") or "a quiet moment")
                if not (16 <= len(poem.split()) <= 220) or poem.count("\n") < 2:
                    continue
                if BAD_RE.search(poem) or ARCHAIC_RE.search(poem):
                    continue
                if push(make_row(
                    f"poem-{i}", "/human /poem",
                    f'Write a vivid poem titled "{title}" with natural rhythm.',
                    poem, f"poem-{i}", "yoonholee/poetry-greats-public-domain", "CC0-1.0",
                )):
                    n += 1
            print(f"  poetry_greats: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  poetry_greats skipped:", type(e).__name__, e, flush=True)

        # 8. Gutenberg Poetry Corpus (Public Domain, streamed 4-line stanzas)
        try:
            print("Streaming biglam/gutenberg-poetry-corpus...", flush=True)
            ds = load_dataset("biglam/gutenberg-poetry-corpus", split="train", streaming=True)
            buf, n = [], 0
            for idx, r in enumerate(ds):
                if n >= caps["gutenberg_poetry"] or idx > caps["gutenberg_poetry"] * 15:
                    break
                ln = clean(r.get("line") or r.get("s") or "")
                if not ln or BAD_RE.search(ln) or ARCHAIC_RE.search(ln):
                    buf.clear()
                    continue
                buf.append(ln)
                if len(buf) == 4:
                    stanza = "\n".join(buf)
                    buf.clear()
                    if 16 <= len(stanza.split()) <= 70 and push(make_row(
                        f"gpoem-{idx}", "/human /poem",
                        "Write a short four-line poem with clear imagery and natural rhythm.",
                        stanza, f"gpoem-{idx // 20}",
                        "biglam/gutenberg-poetry-corpus", "Public Domain",
                    )):
                        n += 1
            print(f"  gutenberg_poetry: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  gutenberg_poetry skipped:", type(e).__name__, e, flush=True)

        # 9. Databricks Dolly-15k (CC-BY-SA-3.0)
        try:
            print("Loading databricks/databricks-dolly-15k...", flush=True)
            ds = load_dataset("databricks/databricks-dolly-15k", split="train")
            n = 0
            for i, r in enumerate(ds):
                if n >= caps["dolly"]:
                    break
                cat = r.get("category", "")
                if cat not in ("creative_writing", "brainstorming", "summarization"):
                    continue
                ctx = clean(r.get("context", ""))
                p = clean(r.get("instruction", "")) + (f"\n\n{ctx}" if ctx else "")
                a = clean(r.get("response", ""))
                if not p or not a or BAD_RE.search(p) or BAD_RE.search(a) or not (10 <= len(a.split()) <= 260):
                    continue
                cmd = "/human /summary" if cat == "summarization" else "/human"
                if push(make_row(f"dolly-{i}", cmd, p, a, f"dolly-{i}", "databricks/databricks-dolly-15k", "CC-BY-SA-3.0")):
                    n += 1
            print(f"  dolly: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  dolly skipped:", type(e).__name__, e, flush=True)

        # 10. OASST1 (Apache-2.0)
        try:
            print("Loading OpenAssistant/oasst1...", flush=True)
            ds = load_dataset("OpenAssistant/oasst1", split="train")
            prompters = {
                r["message_id"]: clean(r["text"])
                for r in ds
                if r.get("lang") == "en" and not r.get("deleted") and not r.get("synthetic")
                and r.get("review_result") and r.get("role") == "prompter" and not r.get("parent_id")
            }
            n = 0
            for r in ds:
                if n >= caps["oasst1"]:
                    break
                if (
                    r.get("lang") != "en" or r.get("deleted") or r.get("synthetic")
                    or not r.get("review_result") or r.get("rank") != 0
                    or r.get("parent_id") not in prompters
                ):
                    continue
                p, a = prompters[r["parent_id"]], clean(r["text"])
                if not (12 <= len(a.split()) <= 220) or BAD_RE.search(p) or BAD_RE.search(a):
                    continue
                if push(make_row(f"oasst-{r['message_id']}", "/human", p, a, f"oasst-{r['parent_id']}", "OpenAssistant/oasst1", "Apache-2.0")):
                    n += 1
            print(f"  oasst1: +{n}", flush=True)
        except SKIP_ERRORS as e:
            print("  oasst1 skipped:", type(e).__name__, e, flush=True)

    # Shuffle & 98/1/1 split for large scale (validation/test stay crisp ~3K each at 300K!)
    rng.shuffle(rows)
    n_total = len(rows)
    n_eval = max(1, min(3000, n_total // 20)) if n_total >= 40 else max(1, n_total // 5)
    splits = {
        "test": rows[:n_eval],
        "validation": rows[n_eval : 2 * n_eval],
        "train": rows[2 * n_eval :],
    }

    stats = {
        "total_rows": n_total,
        "commands": dict(Counter(r["command"] for r in rows)),
        "sources": dict(source_counts),
        "splits": {},
    }
    for sp, items in splits.items():
        if not items:
            continue
        shards = write_parquet_shards(items, out_dir / "data" / sp)
        stats["splits"][sp] = {"rows": len(items), "shards": shards}

    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    write_card(out_dir, stats)
    print(f"\nDONE: {n_total:,} total rows saved to {out_dir}")
    print(json.dumps(stats["commands"], indent=2))
    return stats


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/syllune-human-style-300k")
    build_300k(dest, include_hub="--local-only" not in sys.argv)
