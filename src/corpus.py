"""Rebuild private writing examples from content-pinned Hub files."""

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import data
from .expanded import VERSION, damage, extra_rows

SOURCES = {
    "no": (
        "HuggingFaceH4/no_robots",
        "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
        "data/train-00000-of-00001.parquet",
        "76d64120a2ab20eb85d6b22bdced5b1ec638a6213a97004741006745c92489ef",
        "CC-BY-NC-4.0",
    ),
    "oasst": (
        "OpenAssistant/oasst1",
        "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "2023-04-12_oasst_ready.messages.jsonl.gz",
        "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c",
        "Apache-2.0",
    ),
    "posts": (
        "NeuML/neuml-linkedin-202501",
        "90233fe76de8f568ad8741c1785f8f31cab3adcc",
        "posts.csv",
        "d73a1847e4162f3527bde8d51bab29fc147010ac9859a6acec165d02d55351fa",
        "Apache-2.0",
    ),
}
# Only the LinkedIn prompts are constructed. The responses are excerpts.
POSTS = {
    21: "Announce txtai rag app v0.9.0 on LinkedIn. Mention that Docling now extracts text from documents.",
    35: "Promote an article about two years of building txtai and lessons other builders can use. Write a friendly LinkedIn teaser.",
    42: "Write a LinkedIn teaser for an article about finding trending AI topics and people with graphs and agents on Hugging Face Posts.",
    56: "Tease agent support in the next txtai release on LinkedIn. Keep it upbeat and short.",
    84: "Invite LinkedIn followers to read NeuML's fall newsletter covering the last few months.",
    98: "Recommend a LinkedIn article comparing txtai with LangChain, LlamaIndex and Chroma DB to developers evaluating tools.",
    126: "Write a short LinkedIn teaser for two upcoming YouTube videos on txtai over the next few weeks.",
    147: "Write a quick LinkedIn thank-you for Star History mentioning txtai in a blog on open-source AI search.",
    168: "Promote a LinkedIn article on building multimodal knowledge graphs automatically with embedding models. Open with a question about how to build one.",
    189: "Write a one-line LinkedIn invitation to read an article about extracting structured data using RAG.",
    203: "Write a short LinkedIn post about smaller summarization models in txtai. Contrast them with LLMs and ask a question.",
    224: "Ask LinkedIn readers if they know txtai can run prompts using llama.cpp and LLM APIs through LiteLLM.",
}


def fetch(token=False):
    result = {}
    for k, (repo, rev, file, _, _) in SOURCES.items():
        result[k] = Path(
            hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=file,
                revision=rev,
                token=token,
            )
        )
    return result


def candidates(files):
    import pyarrow.parquet as pq

    for k, (_, _, _, expected, _) in SOURCES.items():
        if hashlib.sha256(files[k].read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source: {k}")
    for row in pq.read_table(files["no"]).to_pylist():
        msgs = row["messages"]
        if row["category"] in ("Generation", "Rewrite", "Brainstorm", "Chat") and [
            m["role"] for m in msgs
        ] == ["user", "assistant"]:
            yield (
                "no",
                row["prompt_id"],
                msgs[0]["content"],
                msgs[1]["content"],
                row["category"],
            )
    with gzip.open(files["oasst"]) as f:
        messages = {}
        for line in f:
            m = json.loads(line)
            if (
                m["lang"] != "en"
                or m["deleted"]
                or m["synthetic"]
                or not m.get("review_result")
            ):
                continue
            labels = m.get("labels") or {}
            if any(
                labels.get(k, {}).get("value", 1) > 0
                for k in ("spam", "pii", "not_appropriate", "lang_mismatch")
            ):
                continue
            if m["role"] == "prompter" and not m.get("parent_id"):
                messages[m["message_id"]] = m["text"]
            elif (
                m.get("rank") == 0
                and m.get("parent_id") in messages
                and labels.get("quality", {}).get("value", 0) >= 0.6
            ):
                yield (
                    "oasst",
                    m["message_id"],
                    messages[m["parent_id"]],
                    m["text"],
                    "assistant",
                )
    with files["posts"].open(encoding="utf8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i in POSTS:
                ans = (
                    row["Post title"]
                    .split("https")[0]
                    .strip()
                    .removesuffix("GitHub:")
                    .strip()
                )
                yield "posts", str(i), POSTS[i], ans, "company"


def build(files, path, token=False):
    selection = Path("data/manifests/writing.json")
    selected = json.loads(selection.read_text())
    selected.update(json.loads(Path("data/manifests/extra.json").read_text()))
    for ref in json.loads(Path("data/manifests/excluded.json").read_text()):
        del selected[ref]
    rows = []
    for k, uid, p, a, _ in candidates(files):
        ref = k + "/" + uid
        if k == "no" and "proof/" + uid in selected:
            ref = "proof/" + uid
            a = re.split(r"(?<=\.)\s+", data.clean(a))[0]
            p = selected[ref]["instruction"] + damage(a, 0)
        if ref not in selected:
            continue
        repo, rev, _, _, license_id = SOURCES[k]
        rows.append(
            {
                "prompt": data.clean(p),
                "answer": data.clean(a),
                "family": selected[ref]["family"],
                "category": selected[ref]["category"],
                "source": repo,
                "revision": rev,
                "record": ref,
                "rights": license_id,
                "language": "en",
                "approved": True,
                "version": VERSION,
            }
        )
    rows.extend(extra_rows(selected, token, path.parent))
    if len(rows) != len(selected) or len({r["record"] for r in rows}) != len(rows):
        raise ValueError("Selection did not reproduce")
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def acquire(version, work, home, token=False):
    if version == VERSION:
        path = build(fetch(token), work / "writing.jsonl", token)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "984048b7108174dd2e49257afc65e539242b279ec026463591f76ef0ed97ce5e"
        ):
            raise ValueError(
                "Writing dataset checksum mismatch. Restore the pinned manifest and code."
            )
        return path
    if version == "seed-v1":
        return data.seed_file(Path("data/seed.tsv"), work / "seed.jsonl")
    return home / "data" / f"{version}.jsonl"
