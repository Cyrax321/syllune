"""Reject questionable records instead of silently rewriting the training set."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from .benchmark import briefs, cases
from .inference import prefix


def clean(s):
    return "\n".join(
        " ".join(line.split()) for line in unicodedata.normalize("NFKC", s).splitlines()
    ).strip()


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def similar(a, b, threshold):
    # SequenceMatcher upper bounds avoid expensive alignments for unrelated rows.
    matcher = SequenceMatcher(None, a, b)
    return (
        matcher.real_quick_ratio() > threshold
        and matcher.quick_ratio() > threshold
        and matcher.ratio() > threshold
    )


def prepare(path, version, seed, reserved=()):
    if not path.is_file():
        raise FileNotFoundError(f"Add reviewed JSONL to {path}. See data/README.md.")
    raw = path.read_bytes()
    rows = []
    held = [key(s) for s in briefs + [c["prompt"] for c in cases()] + list(reserved)]
    held_words = [set(h.split()) for h in held]
    seen = []
    # Keep the fast vectorized character histogram check for smaller corpora,
    # and add a cheap length + word-overlap filter before SequenceMatcher.
    hist = np.zeros((2 * len(raw.splitlines()), 64), dtype=np.int32)
    sizes = np.zeros(len(hist), dtype=np.int32)
    word_sets = []
    groups = {}
    for n, line in enumerate(raw.decode().splitlines(), 1):
        r = json.loads(line)
        if not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("prompt", "answer", "family", "category", "source", "rights")
        ):
            raise ValueError(f"Missing provenance or text at row {n}")
        if (
            r.get("approved") is not True
            or r.get("version") != version
            or r.get("language") != "en"
        ):
            raise ValueError(f"Unreviewed or mismatched row {n}")
        for k in ("prompt", "answer"):
            s = r[k] = clean(r[k])
            words = key(s).split()
            if (
                len(words) < 3
                or max(Counter(words).values()) > max(3, len(words) * 0.35)
                or re.search(
                    r"@|https?://|www\.|(?:\d[ .()+-]*){7}|<\||\|>|(.)\1{5}",
                    s,
                    re.IGNORECASE,
                )
            ):
                raise ValueError(f"PII, control token or quality risk at row {n}")
            norm = key(s)
            wset = set(words)
            for h, hw in zip(held, held_words, strict=True):
                if h in norm:
                    raise ValueError(f"Benchmark overlap at row {n}")
                if (
                    len(hw) > 2
                    and 2 * len(wset & hw) >= 0.6 * (len(wset) + len(hw))
                    and similar(h, norm, 0.88)
                ):
                    raise ValueError(f"Benchmark overlap at row {n}")
            idx = len(seen)
            hist[idx] = np.bincount([ord(c) % 64 for c in norm], minlength=64)
            sizes[idx] = len(norm)
            if idx:
                bound = np.minimum(hist[idx], hist[:idx]).sum(axis=1)
                for prior in np.flatnonzero(200 * bound > 92 * (sizes[:idx] + len(norm))):
                    pwset = word_sets[prior]
                    if (
                        len(wset) > 2
                        and len(pwset) > 2
                        and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                    ):
                        continue
                    if similar(seen[prior], norm, 0.92):
                        raise ValueError(f"Duplicate at row {n} vs {int(prior) // 2 + 1}")
            seen.append(norm)
            word_sets.append(wset)
        groups.setdefault(r["family"], []).append(r)
        rows.append(r)
    names = sorted(groups)
    if len(names) < 10:
        raise ValueError("Need at least ten independent families")
    random.Random(seed).shuffle(names)
    k = len(names) // 10
    splits = {
        s: [r for f in families for r in groups[f]]
        for s, families in zip(
            ("test", "validation", "train"),
            (names[:k], names[k : k * 2], names[k * 2 :]),
        )
    }
    return splits, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "version": version,
        "counts": {s: len(v) for s, v in splits.items()},
        "categories": dict(Counter(r["category"] for r in rows)),
        "sources": dict(Counter(r["source"] for r in rows)),
    }


def encode(tok, row, limit):
    text = prefix(tok, row["prompt"])
    full = tok.apply_chat_template(
        [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["answer"]},
        ],
        tokenize=False,
    )
    ids = tok.encode(full, add_special_tokens=False)
    start = tok.encode(text, add_special_tokens=False)
    if (
        ids[: len(start)] != start
        or tok.eos_token_id not in ids[len(start) :]
        or len(ids) > limit
    ):
        raise ValueError(
            "Template mismatch or example too long. Review before training."
        )
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(start) + ids[len(start) :],
    }


def seed_file(source, path):
    instructions = {
        "caption": "Write a short Instagram caption without hashtags.",
        "hooks": "Give three distinct opening hooks, one per line.",
        "x": "Write a wry X post in under 25 words.",
        "story": "Write a tiny fictional scene with dialogue.",
        "ad": "Write one short ad for this offer.",
        "thread": "Write a two-post X thread, numbered on separate lines.",
        "video": "Give a YouTube title and description on separate lines.",
        "rewrite": "Rewrite as a casual message to a friend.",
        "voice": "Turn these notes into a thoughtful first-person post.",
        "linkedin": "Write a short reflective LinkedIn post in the first person.",
    }
    lines = []
    for line in source.read_text().splitlines():
        category, brief, answer = line.split("\t")
        lines.append(
            json.dumps(
                {
                    "prompt": instructions[category] + " " + brief,
                    "answer": answer.replace("|", "\n"),
                    "family": hashlib.sha256(brief.encode()).hexdigest(),
                    "category": category,
                    "source": "original synthetic draft",
                    "rights": "private smoke test only",
                    "language": "en",
                    "approved": True,
                    "version": "seed-v1",
                }
            )
        )
    path.write_text("\n".join(lines) + "\n")
    return path
