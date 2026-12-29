"""Private v2 sources. Grammar benchmark data never enters the training iterator."""

import hashlib
import json
import re
import zlib
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download

VERSION = "writing-nc-v2"
TALK = (
    "brianist/empathetic_dialogues",
    "aa769285658e99e101925beef8db6398ad4ee87f",
    "data/train-00000-of-00001.parquet",
    "52e9e77baa8eca127949084c2ec281d930accc91b1594d819e9d2e9a0d8c4823",
)
JFLEG = (
    "jhu-clsp/jfleg",
    "8b9fb0e6b3456ed57c9ba5524ef9e26b01177750",
    "data/validation-00000-of-00001.parquet",
    "102d7bd261223c00e2a39f0dd239857de9e5f91f94ae2aefbdd50a38ac6fddf8",
)
SCIENCE = (
    "common-pile/arxiv_papers_filtered",
    "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
    "arxiv-papers-0000.json.gz",
    "fc48cc2554ef745ee538a15dac5370046826c4af514ce248c7113404edf11ba4",
)


def parquet(spec, token=False):
    import pyarrow.parquet as pq

    repo, rev, file, digest = spec
    path = Path(
        hf_hub_download(
            repo_id=repo, repo_type="dataset", revision=rev, filename=file, token=token
        )
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected parquet hash")
    return pq.read_table(path).to_pylist()


def science_bytes(cache):
    # Only fetch the first 8 MiB of the public gzip shard. Discard its incomplete tail.
    repo, rev, file, digest = SCIENCE
    size = 8 * 1024**2
    path = cache / f"{digest}.gz"
    if not path.exists():
        with httpx.stream(
            "GET",
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}",
            headers={"Range": f"bytes=0-{size - 1}"},
            follow_redirects=True,
            timeout=90,
        ) as response:
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_bytes(65536):
                buf.extend(chunk)
                if len(buf) >= size:
                    break
        if hashlib.sha256(buf[:size]).hexdigest() != digest:
            raise ValueError("Unexpected science shard prefix")
        path.write_bytes(buf[:size])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Damaged shard prefix")
    return raw


def conversations(rows):
    from .data import clean

    opening = {}
    for r in rows:
        uid = r["conv_id"]
        text = clean(r["utterance"].replace("_comma_", ","))
        if r["utterance_idx"] == 1:
            opening[uid] = text
        if r["utterance_idx"] == 2 and uid in opening:
            yield uid, opening.pop(uid), text


def papers(raw):
    lines = zlib.decompressobj(31).decompress(raw).split(b"\n")[:-1]
    for line in lines:
        paper = json.loads(line)
        meta = paper["metadata"]
        if not re.fullmatch(
            r"Creative Commons - Attribution - https://creativecommons.org/licenses/by/[34]\.0/",
            meta["license"],
        ):
            continue
        text = paper["text"]
        match = re.search(r"###### Abstract\.?\s*\n\n(.+?)(?:\n\n|\Z)", text, re.DOTALL)
        if not match or not text.startswith("# "):
            continue
        title = " ".join(text[2:].split("\n\n")[0].split())
        abstract = " ".join(match[1].split())
        if not 15 < len(title) < 150 or not 120 < len(abstract) < 1300:
            continue
        if re.search(
            r"[$\\{}\[\]#@_]|\d{4}|\b(?:crypt\w*|cipher\w*|rsa|lattice\w*|factorization|elliptic|discrete logarithm|virus\w*|pathogen\w*|bacteri\w*|dna|protein\w*|genom\w*|attack\w*|encryption|patient\w*|disease\w*)\b",
            title + " " + abstract,
            re.IGNORECASE,
        ):
            continue
        if not re.search(
            r"\b(the|we|an|of)\b", abstract, re.IGNORECASE
        ) or not abstract.endswith("."):
            continue
        yield paper["id"], title, abstract, meta


def damage(text, i):
    # Perturb the source only. Keep the author's own sentence as the target.
    changes = [
        ("we show", "we shows"),
        ("we present", "we presents"),
        ("we propose", "we proposes"),
        ("we find", "we finds"),
        ("we study", "we studies"),
        ("we introduce", "we introduces"),
        ("we investigate", "we investigates"),
        ("we consider", "we considers"),
        ("we demonstrate", "we demonstrates"),
        ("we provide", "we provides"),
        ("we describe", "we describes"),
        ("we prove", "we proves"),
        ("this paper", "these paper"),
        ("there are", "there is"),
        ("results show", "results shows"),
        ("we have", "we has"),
        ("can be", "can is"),
        ("are", "is"),
        ("were", "was"),
        ("is", "are"),
        ("was", "were"),
        ("has", "have"),
        ("have", "has"),
    ]
    for old, new in changes:
        m = re.search(r"\b" + old + r"\b", text, re.IGNORECASE)
        if m:
            return (
                text[: m.start()]
                + (new.capitalize() if m[0][0].isupper() else new)
                + text[m.end() :]
            )
    for old, new in [
        ("their", "there"),
        ("your", "youre"),
        ("with", "wiht"),
        ("and", "adn"),
        ("from", "form"),
        ("the", "teh"),
    ]:
        if " " + old + " " in text:
            return text.replace(" " + old + " ", " " + new + " ", 1)
    return text[0].lower() + text[1:-1] if i % 2 else text.replace(" the ", " teh ", 1)


def extra_candidates(rows, raw):
    for uid, p, a in conversations(rows):
        yield "talk/" + uid, p, a, None
    for uid, title, abstract, meta in papers(raw):
        yield (
            "title/" + uid,
            "Write a concise scientific title for this abstract.\n" + abstract,
            title,
            meta,
        )
        sentences = re.split(r"(?<=[.!?]) +(?=[A-Z])", abstract)
        for i, s in enumerate(sentences):
            if (
                not 48 <= len(s) <= 220
                or not s.endswith(".")
                or not s[0].isupper()
                or re.search(r"\b(?:e\.g|i\.e|Fig|al)\.", s)
            ):
                continue
            broken = damage(s, i)
            if broken != s:
                yield (
                    "edit/" + uid,
                    "Correct the grammar of this research sentence. Keep its meaning and return only the sentence.\n"
                    + broken,
                    s,
                    meta,
                )
                break


def extra_rows(selected, token, cache):
    talk = parquet(TALK, token)
    raw = science_bytes(cache)
    for ref, p, a, meta in extra_candidates(talk, raw):
        if ref not in selected:
            continue
        entry = selected[ref]
        repo, rev, _, _ = SCIENCE if meta else TALK
        if not meta:
            p = entry["instruction"] + "\n" + p
        row = {
            "prompt": p,
            "answer": a,
            "source": repo,
            "revision": rev,
            "category": entry["category"],
            "family": entry["family"],
            "record": ref,
            "rights": meta["license"] if meta else "CC-BY-NC-4.0",
            "language": "en",
            "approved": True,
            "version": VERSION,
        }
        if meta:
            row.update(authors=meta["authors"], url=meta["url"])
        yield row
