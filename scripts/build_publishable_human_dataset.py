"""Build a publishable, multi-command, anti-slop human-style dataset for any LLM.

Run on Colab (or a machine with disk space) to assemble 12K-16K+ clean,
style-audited, deduplicated, provenance-tracked rows split into:
  - permissive/  (MIT, CC0, Public Domain, Apache-2.0, CC-BY-4.0, CC-BY-SA-3.0)
  - nc_addon/    (optional research-only CC-BY-NC-4.0 / CC-BY-NC-SA-4.0)

Commands:
  /human          Natural anti-slop human writing
  /human /edit    Minimal effective rewrite preserving facts, numbers & quotes
  /human /keep    Preserve already-good human text without over-editing
  /human /story   Vivid, varied-rhythm human fiction / narrative
  /human /poem    Concise imagery & rhythm (public-domain poetry)
  /human /summary Faithful compression / summarization
  /human /plain   Meaning-preserving plain-English paraphrase (PAWS label==1)
  /audit          Transparent pattern-based style audit (no detector claims)

Usage (Colab):
    python scripts/build_publishable_human_dataset.py /content/drive/MyDrive/syllune/datasets/syllune-human-style-v1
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

from src import style

BAD_RE = re.compile(
    r"@|https?://|www\.|(?:\d[ .()+-]*){7}|<\||\|>|(.)\1{5}",
    re.IGNORECASE,
)
ARCHAIC_RE = re.compile(
    r"\b(?:thou|thee|thy|thine|hath|doth|wherefore|whence|forsooth|ye)\b",
    re.IGNORECASE,
)


def clean(text):
    return "\n".join(" ".join(ln.split()) for ln in str(text).splitlines()).strip()


def has_new_numbers(source, target):
    return bool(set(re.findall(r"\d+", target)) - set(re.findall(r"\d+", source)))


def format_audit_report(text):
    res = style.audit(text)
    findings = []
    if res["slop_hits"]:
        findings.append(f"cliche_words: {', '.join(sorted(set(res['slop_hits'])))}")
    for name, count in res["anti_patterns"].items():
        if count:
            findings.append(f"{name}: {count}")
    if res["em_dash_per_100w"] > 1.5:
        findings.append(f"em_dash_overuse: {res['em_dash_count']} ({res['em_dash_per_100w']}/100w)")
    if res["bold_spans"] > 2:
        findings.append(f"bold_overuse: {res['bold_spans']}")
    if not findings:
        return "Clean style: no cliché lexicon hits or structural anti-patterns found."
    return "Style issues found:\n" + "\n".join(f"- {line}" for line in findings)


def make_row(
    rid,
    command,
    body_prompt,
    answer,
    family,
    source,
    license_id,
    rejected="",
    fact_safe=True,
    commercial_ok=True,
):
    a = clean(answer)
    p = f"{command} {clean(body_prompt)}".strip()
    st = style.audit(a)
    return {
        "id": rid,
        "command": command,
        "prompt": p,
        "answer": a,
        "chosen": a,
        "rejected": clean(rejected) if rejected else "",
        "family": family,
        "source": source,
        "license": license_id,
        "commercial_ok": commercial_ok,
        "fact_safe": fact_safe,
        "language": "en",
        "style_clean": st["is_clean_human_style"],
        "slop_hits": len(st["slop_hits"]),
        "sentence_len_std": st["sentence_len_std"],
        "words": st["words"],
    }


def split_by_family(rows, seed=46):
    groups = {}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
    fams = sorted(groups)
    random.Random(seed).shuffle(fams)
    k = max(1, len(fams) // 10)
    return {
        "test": [r for f in fams[:k] for r in groups[f]],
        "validation": [r for f in fams[k : 2 * k] for r in groups[f]],
        "train": [r for f in fams[2 * k :] for r in groups[f]],
    }


def dedup_rows(rows):
    seen = set()
    kept = []
    for r in rows:
        sig = (
            r["command"],
            " ".join(re.findall(r"\w+", r["prompt"].casefold())),
            " ".join(re.findall(r"\w+", r["answer"].casefold())),
        )
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(r)
    return kept


def write_dataset_card(out_dir, stats):
    card = f"""---
license: other
language:
- en
task_categories:
- text-generation
- text2text-generation
pretty_name: Syllune Human Style v1
tags:
- creative-writing
- anti-slop
- style-control
- rewriting
- dpo
- sft
---

# Syllune Human Style v1

A reproducible, multi-command, editorial anti-slop dataset for training and evaluating natural human prose, vivid creative writing, faithful paraphrasing, and transparent style auditing. Made by Under Research Labs.

## Purpose & Scope

This dataset teaches **explicit controllable writing-craft commands** focused on clarity, concrete detail, varied sentence rhythm, cutting filler/clichés, and preserving provided facts/numbers/quotes. It is **not** designed or benchmarked for bypassing academic integrity or AI-detection systems.

## Commands

| Command | Purpose |
| --- | --- |
| `/human` | Natural, concrete, anti-slop human prose |
| `/human /edit` | Minimal effective rewrite cutting filler while preserving facts & quotes |
| `/human /keep` | Preserve already-good human writing without over-editing |
| `/human /story` | Vivid, varied-rhythm human narrative / fiction |
| `/human /poem` | Concise imagery & rhythm (public-domain poetry) |
| `/human /summary` | Faithful compression / summarization |
| `/human /plain` | Meaning-preserving plain-English paraphrase (`PAWS` `label == 1`) |
| `/audit` | Transparent rule-based style audit listing named patterns |

## Splits & Counts

```json
{json.dumps(stats, indent=2)}
```

- **`permissive/`** contains **only** MIT, CC0-1.0, Public Domain, Apache-2.0, CC-BY-4.0, and CC-BY-SA-3.0 sources (safe for broad redistribution with attribution & ShareAlike notices where required).
- **`nc_addon/`** (optional) isolates noncommercial research sources (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`).

## Attribution

- `blader/humanizer` (MIT, Copyright 2025 Siqi Chen)
- `hardikpandya/stop-slop` (MIT, Copyright 2025 Hardik Pandya)
- `petergyang/no-ai-slop` (MIT, Copyright 2026 Peter Yang)
- `conorbronsdon/avoid-ai-writing` (MIT, Copyright 2026 Conor Bronsdon)
- `databricks/databricks-dolly-15k` (CC-BY-SA-3.0)
- `mintujupally/ROCStories` (CC-BY-4.0)
- `yoonholee/poetry-greats-public-domain` (CC0-1.0)
- `Despina/project_gutenberg` (Public Domain)
- `paws/labeled_final` (CC0-1.0 / Wikipedia)
- `OpenAssistant/oasst1` (Apache-2.0)
- Optional NC add-on: `roskoN/dailydialog` (CC-BY-NC-SA-4.0)
"""
    (out_dir / "README.md").write_text(card)


def build_all(out_dir, seed=46, include_hub=True, include_nc=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    permissive = []
    nc_rows = []

    # 1. Seed with our pinned MIT editorial rewrite/preserve pairs (always included!)
    for p in style.load_style_pairs(strict_facts=False, include_preserve=True):
        cmd = "/human /keep" if p["kind"] == "preserve" else "/human /edit"
        body = p["rejected"]
        permissive.append(
            make_row(
                rid=p["id"],
                command=cmd,
                body_prompt=body,
                answer=p["chosen"],
                family=f"mit-{p['source'].split('/')[-1]}-{p['id']}",
                source=p["source"],
                license_id="MIT",
                rejected=p["rejected"] if p["kind"] != "preserve" else "",
                fact_safe=p.get("fact_safe", True),
                commercial_ok=True,
            )
        )
        # Also create an /audit example from every sloppy Before passage!
        if p["kind"] == "rewrite" and len(body.split()) >= 5:
            report = format_audit_report(body)
            if report.startswith("Style issues found"):
                permissive.append(
                    make_row(
                        rid=f"audit-{p['id']}",
                        command="/audit",
                        body_prompt=body,
                        answer=report,
                        family=f"mit-{p['source'].split('/')[-1]}-{p['id']}",
                        source=f"{p['source']}+syllune-style",
                        license_id="MIT",
                        fact_safe=True,
                        commercial_ok=True,
                    )
                )

    if include_hub:
        from datasets import load_dataset

        # 2. Databricks Dolly-15k (CC-BY-SA-3.0)
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        for i, r in enumerate(ds):
            cat = r.get("category", "")
            if cat not in ("creative_writing", "brainstorming", "summarization"):
                continue
            ctx = clean(r.get("context", ""))
            p = clean(r.get("instruction", "")) + (f"\n\n{ctx}" if ctx else "")
            a = clean(r.get("response", ""))
            if not p or not a or BAD_RE.search(p) or BAD_RE.search(a) or not (10 <= len(a.split()) <= 260):
                continue
            if not style.audit(a)["is_clean_human_style"]:
                continue
            cmd = "/human /summary" if cat == "summarization" else "/human"
            permissive.append(
                make_row(f"dolly-{i}", cmd, p, a, f"dolly-{i}", "databricks/databricks-dolly-15k", "CC-BY-SA-3.0")
            )

        # 3. ROCStories (CC-BY-4.0) — up to 3,000 vivid human 5-sentence stories
        ds = load_dataset("mintujupally/ROCStories", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        story_prompts = [
            "Write a vivid five-sentence story from this opening:",
            "Tell a complete short scene with a clear turn and ending. Start from:",
            "Write a crisp, natural narrative in five sentences based on:",
        ]
        n_roc = 0
        for i in idxs:
            if n_roc >= 3000:
                break
            r = ds[i]
            story = clean(r.get("text") or " ".join(str(r.get(f"sentence{k}", "")) for k in range(1, 6)))
            if BAD_RE.search(story) or not (20 <= len(story.split()) <= 140):
                continue
            sents = re.split(r"(?<=[.!?])\s+", story)
            if len(sents) < 4:
                continue
            st = style.audit(story)
            if not st["is_clean_human_style"]:
                continue
            permissive.append(
                make_row(
                    f"roc-{i}",
                    "/human /story",
                    f"{story_prompts[n_roc % len(story_prompts)]} {sents[0]}",
                    story,
                    f"roc-{i}",
                    "mintujupally/ROCStories",
                    "CC-BY-4.0",
                )
            )
            n_roc += 1

        # 4. PAWS Wikipedia (CC0-1.0, label==1) — up to 3,000 meaning-preserving paraphrases
        ds = load_dataset("paws", "labeled_final", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_paws = 0
        for i in idxs:
            if n_paws >= 3000:
                break
            r = ds[i]
            if r.get("label") != 1:
                continue
            s1, s2 = clean(r.get("sentence1", "")), clean(r.get("sentence2", ""))
            if not (10 <= len(s2.split()) <= 60) or s1.casefold() == s2.casefold():
                continue
            if BAD_RE.search(s1) or BAD_RE.search(s2) or not style.audit(s2)["is_clean_human_style"]:
                continue
            permissive.append(
                make_row(
                    f"paws-{i}",
                    "/human /plain",
                    f"Paraphrase without changing any fact or relation:\n{s1}",
                    s2,
                    f"paws-{i}",
                    "paws/labeled_final",
                    "CC0-1.0",
                    fact_safe=not has_new_numbers(s1, s2),
                )
            )
            n_paws += 1

        # 5. Public-domain poetry (CC0-1.0) — up to 1,000 poems
        ds = load_dataset("yoonholee/poetry-greats-public-domain", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_poem = 0
        for i in idxs:
            if n_poem >= 1000:
                break
            r = ds[i]
            poem = clean(r.get("poem_text", ""))
            title = clean(r.get("poem_title") or "a quiet moment")
            if not (20 <= len(poem.split()) <= 180) or poem.count("\n") < 2:
                continue
            if BAD_RE.search(poem) or ARCHAIC_RE.search(poem) or not style.audit(poem)["is_clean_human_style"]:
                continue
            permissive.append(
                make_row(
                    f"poem-{i}",
                    "/human /poem",
                    f'Write a vivid poem titled "{title}" with crisp imagery and rhythm.',
                    poem,
                    f"poem-{i}",
                    "yoonholee/poetry-greats-public-domain",
                    "CC0-1.0",
                )
            )
            n_poem += 1

        # 6. Project Gutenberg fiction chunks (Public Domain, streamed) — up to 2,000 chunks
        ds = load_dataset("Despina/project_gutenberg", "fiction_books_in_chunks", split="train", streaming=True)
        n_gut, seen_gut = 0, 0
        for r in ds:
            seen_gut += 1
            if n_gut >= 2000 or seen_gut > 25000:
                break
            txt = clean(r.get("text") or r.get("chunk") or "")
            if BAD_RE.search(txt) or ARCHAIC_RE.search(txt) or "gutenberg" in txt.lower():
                continue
            if not (45 <= len(txt.split()) <= 190):
                continue
            sents = re.split(r"(?<=[.!?])\s+", txt)
            if len(sents) < 3:
                continue
            rest = " ".join(sents[1:])
            if not style.audit(rest)["is_clean_human_style"]:
                continue
            permissive.append(
                make_row(
                    f"guten-{seen_gut}",
                    "/human /story",
                    f"Continue this scene in natural, vivid prose. Start from: {sents[0]}",
                    rest,
                    f"guten-{hashlib.md5(txt[:60].encode()).hexdigest()[:10]}",
                    "Despina/project_gutenberg",
                    "Public Domain",
                )
            )
            n_gut += 1

        # 7. OASST1 (Apache-2.0) — up to 1,000 reviewed rank-0 English human replies
        ds = load_dataset("OpenAssistant/oasst1", split="train")
        prompters = {}
        n_oa = 0
        for r in ds:
            if r.get("lang") != "en" or r.get("deleted") or r.get("synthetic") or not r.get("review_result"):
                continue
            if r.get("role") == "prompter" and not r.get("parent_id"):
                prompters[r["message_id"]] = clean(r["text"])
        for r in ds:
            if n_oa >= 1000:
                break
            if (
                r.get("lang") != "en"
                or r.get("deleted")
                or r.get("synthetic")
                or not r.get("review_result")
                or r.get("rank") != 0
                or r.get("parent_id") not in prompters
            ):
                continue
            p, a = prompters[r["parent_id"]], clean(r["text"])
            if not (12 <= len(a.split()) <= 200) or BAD_RE.search(p) or BAD_RE.search(a):
                continue
            if not style.audit(a)["is_clean_human_style"]:
                continue
            permissive.append(
                make_row(
                    f"oasst-{r['message_id']}",
                    "/human",
                    p,
                    a,
                    f"oasst-{r['parent_id']}",
                    "OpenAssistant/oasst1",
                    "Apache-2.0",
                )
            )
            n_oa += 1

        # 8. Optional NC add-on: DailyDialog (CC-BY-NC-SA-4.0) — 1,500 natural spoken turns
        if include_nc:
            ds = load_dataset("roskoN/dailydialog", split="train")
            n_dd = 0
            for i, r in enumerate(ds):
                if n_dd >= 1500:
                    break
                turns = r.get("dialog") or r.get("utterances") or []
                if len(turns) < 2:
                    continue
                u1, u2 = clean(turns[0]), clean(turns[1])
                if not (8 <= len(u2.split()) <= 90) or BAD_RE.search(u1) or BAD_RE.search(u2):
                    continue
                if not style.audit(u2)["is_clean_human_style"]:
                    continue
                nc_rows.append(
                    make_row(
                        f"dd-{i}",
                        "/human",
                        f"Reply naturally to this message:\n{u1}",
                        u2,
                        f"dd-{i}",
                        "roskoN/dailydialog",
                        "CC-BY-NC-SA-4.0",
                        commercial_ok=False,
                    )
                )
                n_dd += 1

    permissive = dedup_rows(permissive)
    nc_rows = dedup_rows(nc_rows)

    stats = {"permissive": {}, "nc_addon": {}}
    perm_dir = out_dir / "permissive"
    perm_dir.mkdir(exist_ok=True)
    perm_splits = split_by_family(permissive, seed)
    for sp, items in perm_splits.items():
        fp = perm_dir / f"{sp}.jsonl"
        fp.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items))
        stats["permissive"][sp] = {
            "rows": len(items),
            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()[:16],
        }
    stats["permissive"]["commands"] = dict(Counter(r["command"] for r in permissive))
    stats["permissive"]["sources"] = dict(Counter(r["source"] for r in permissive))
    stats["permissive"]["total"] = len(permissive)

    if nc_rows:
        nc_dir = out_dir / "nc_addon"
        nc_dir.mkdir(exist_ok=True)
        nc_splits = split_by_family(nc_rows, seed)
        for sp, items in nc_splits.items():
            fp = nc_dir / f"{sp}.jsonl"
            fp.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items))
            stats["nc_addon"][sp] = {
                "rows": len(items),
                "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()[:16],
            }
        stats["nc_addon"]["total"] = len(nc_rows)

    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    write_dataset_card(out_dir, stats)
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/syllune-human-style-v1")
    build_all(dest, include_hub="--local-only" not in sys.argv)
