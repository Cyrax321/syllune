"""Rebuild private writing examples from content-pinned Hub files."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import data
from .expanded import VERSION, damage, extra_rows

VERSION_V3 = "writing-nc-v3"
VERSION_V4 = "writing-nc-v4"
VERSION_V5 = "writing-nc-v5"
VERSION_V6 = "writing-nc-v6"
SLOP_RE = re.compile(
    r"\b(?:as an ai|i(?:'m| am) an ai|language model|delve into|"
    r"it is important to note|it's important to note|in conclusion,|"
    r"tapestry|testament to|ever-evolving landscape|navigate the complexities)\b",
    re.IGNORECASE,
)
RISK_RE = re.compile(
    r"@|https?://|www\.|(?:\d[ .()+-]*){7}|<\||\|>|(.)\1{5}",
    re.IGNORECASE,
)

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


def is_clean_v3_pair(prompt, answer, min_words=12, max_words=200, max_total=260):
    p, a = data.clean(prompt), data.clean(answer)
    if not p or not a or SLOP_RE.search(a) or RISK_RE.search(p) or RISK_RE.search(a):
        return False
    pw, aw = data.key(p).split(), data.key(a).split()
    if (
        len(pw) < 3
        or not (min_words <= len(aw) <= max_words)
        or len(pw) + len(aw) > max_total
    ):
        return False
    for words in (pw, aw):
        if max(Counter(words).values()) > max(3, len(words) * 0.35):
            return False
    return True


def _no_robots_v3_candidates(files):
    import pyarrow.parquet as pq

    for row in pq.read_table(files["no"]).to_pylist():
        msgs = row["messages"]
        if row["category"] in (
            "Generation",
            "Brainstorm",
            "Rewrite",
            "Summarize",
            "Chat",
        ) and [m["role"] for m in msgs] == ["user", "assistant"]:
            yield (
                "no",
                row["prompt_id"],
                msgs[0]["content"],
                msgs[1]["content"],
                row["category"].lower(),
            )


def build_v3(files, path, token=False, reserved=(), talk_cap=120, oasst_cap=500):
    import numpy as np

    from .benchmark import briefs, cases

    selected = json.loads(Path("data/manifests/writing.json").read_text())
    selected.update(json.loads(Path("data/manifests/extra.json").read_text()))
    excluded = set(json.loads(Path("data/manifests/excluded.json").read_text()))
    for ref in excluded:
        selected.pop(ref, None)

    held = [
        data.key(s)
        for s in briefs + [c["prompt"] for c in cases()] + list(reserved)
    ]
    held_words = [set(h.split()) for h in held]
    cap = 16000
    hist = np.zeros((cap, 64), dtype=np.int32)
    sizes = np.zeros(cap, dtype=np.int32)
    seen = []
    word_sets = []
    exact_seen = set()

    def is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
        if norm in exact_seen:
            return True
        idx = len(seen)
        h = np.bincount([ord(c) % 64 for c in norm], minlength=64).astype(np.int32)
        if idx:
            bound = np.minimum(h, hist[:idx]).sum(axis=1)
            for prior in np.flatnonzero(200 * bound > 92 * (sizes[:idx] + len(norm))):
                pwset = word_sets[prior]
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(seen[prior], norm, 0.92):
                    return True
        for prev, pwset, ph, ps in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            if 200 * np.minimum(h, ph).sum() > 92 * (ps + len(norm)):
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(prev, norm, 0.92):
                    return True
        extra_seen.append(norm)
        extra_wsets.append(wset)
        extra_hist.append(h)
        extra_sizes.append(len(norm))
        return False

    def accept_dedup(p, a):
        nonlocal hist, sizes
        norms = [data.key(p), data.key(a)]
        extra_seen, extra_wsets, extra_hist, extra_sizes = [], [], [], []
        for norm in norms:
            wset = set(norm.split())
            for h, hw in zip(held, held_words, strict=True):
                if h in norm:
                    return False
                if (
                    len(hw) > 2
                    and 2 * len(wset & hw) >= 0.6 * (len(wset) + len(hw))
                    and data.similar(h, norm, 0.88)
                ):
                    return False
            if is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
                return False
        for norm, wset, h, size in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            idx = len(seen)
            if idx >= len(hist):
                hist_new = np.zeros((len(hist) * 2, 64), dtype=np.int32)
                hist_new[: len(hist)] = hist
                hist = hist_new
                sizes_new = np.zeros(len(sizes) * 2, dtype=np.int32)
                sizes_new[: len(sizes)] = sizes
                sizes = sizes_new
            hist[idx] = h
            sizes[idx] = size
            seen.append(norm)
            word_sets.append(wset)
            exact_seen.add(norm)
        return True

    def make_row(p, a, family, category, source, revision, ref, rights, extra=None):
        row = {
            "prompt": data.clean(p),
            "answer": data.clean(a),
            "family": family,
            "category": category,
            "source": source,
            "revision": revision,
            "record": ref,
            "rights": rights,
            "language": "en",
            "approved": True,
            "version": VERSION_V3,
        }
        if extra:
            row.update(extra)
        return row

    rows = []
    used_refs = set()

    # 1. Keep curated proof, posts, science titles and science edits from v2.
    extra_selected = {
        k: v
        for k, v in selected.items()
        if k.startswith(("talk/", "title/", "edit/"))
    }
    talk_rows = []
    for r in extra_rows(extra_selected, token, path.parent):
        r["version"] = VERSION_V3
        if r["record"].startswith("talk/"):
            talk_rows.append(r)
        else:
            if accept_dedup(r["prompt"], r["answer"]):
                rows.append(r)
                used_refs.add(r["record"])

    for k, uid, p, a, _ in candidates(files):
        ref = k + "/" + uid
        if k == "no" and "proof/" + uid in selected:
            ref = "proof/" + uid
            a = re.split(r"(?<=\.)\s+", data.clean(a))[0]
            p = selected[ref]["instruction"] + damage(a, 0)
            repo, rev, _, _, license_id = SOURCES[k]
            if is_clean_v3_pair(p, a, min_words=5, max_words=200) and accept_dedup(p, a):
                rows.append(
                    make_row(
                        p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id
                    )
                )
                used_refs.add(ref)
        elif k == "posts" and ref in selected:
            repo, rev, _, _, license_id = SOURCES[k]
            if accept_dedup(p, a):
                rows.append(
                    make_row(
                        p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id
                    )
                )
                used_refs.add(ref)

    # 2. Downsample EmpatheticDialogues to the richer turns so warmth stays without brevity collapse.
    talk_rows.sort(key=lambda r: (-len(r["answer"].split()), r["record"]))
    kept_talk = 0
    for r in talk_rows:
        if kept_talk >= talk_cap:
            break
        if len(r["answer"].split()) >= 8 and accept_dedup(r["prompt"], r["answer"]):
            rows.append(r)
            used_refs.add(r["record"])
            kept_talk += 1

    # 3. Expand No Robots human writing, brainstorming, rewriting and summarizing.
    nr_repo, nr_rev, _, _, nr_license = SOURCES["no"]
    for _, uid, p, a, cat in _no_robots_v3_candidates(files):
        ref = "no/" + uid
        if ref in excluded or "proof/" + uid in selected or ref in used_refs:
            continue
        if not is_clean_v3_pair(p, a, min_words=12, max_words=200):
            continue
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"nr-{uid}"
            category = entry["category"] if entry else cat
            rows.append(
                make_row(p, a, family, category, nr_repo, nr_rev, ref, nr_license)
            )
            used_refs.add(ref)

    # 4. Expand OASST1 clean, non-synthetic, reviewed human conversations.
    oa_repo, oa_rev, _, _, oa_license = SOURCES["oasst"]
    kept_oa = 0
    for k, uid, p, a, _ in candidates(files):
        if k != "oasst":
            continue
        if kept_oa >= oasst_cap:
            break
        ref = "oasst/" + uid
        if ref in excluded or ref in used_refs:
            continue
        if not is_clean_v3_pair(p, a, min_words=12, max_words=180):
            continue
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"oasst-{uid}"
            category = entry["category"] if entry else "conversation"
            rows.append(
                make_row(p, a, family, category, oa_repo, oa_rev, ref, oa_license)
            )
            used_refs.add(ref)
            kept_oa += 1

    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def _no_robots_v4_candidates(files):
    import pyarrow.parquet as pq

    for row in pq.read_table(files["no"]).to_pylist():
        msgs = row["messages"]
        if row["category"] in (
            "Generation",
            "Brainstorm",
            "Rewrite",
            "Summarize",
            "Closed QA",
            "Extract",
            "Chat",
        ) and [m["role"] for m in msgs] == ["user", "assistant"]:
            yield (
                row["prompt_id"],
                msgs[0]["content"],
                msgs[1]["content"],
                row["category"].lower().replace(" ", "_"),
            )


def build_v4(files, path, token=False, reserved=(), talk_cap=140, oasst_cap=300):
    """Balanced length & fact-retention corpus derived from the same 5 pinned sources."""
    import numpy as np

    from .benchmark import briefs, cases

    selected = json.loads(Path("data/manifests/writing.json").read_text())
    selected.update(json.loads(Path("data/manifests/extra.json").read_text()))
    excluded = set(json.loads(Path("data/manifests/excluded.json").read_text()))
    for ref in excluded:
        selected.pop(ref, None)

    held = [
        data.key(s)
        for s in briefs + [c["prompt"] for c in cases()] + list(reserved)
    ]
    held_words = [set(h.split()) for h in held]
    cap = 16000
    hist = np.zeros((cap, 64), dtype=np.int32)
    sizes = np.zeros(cap, dtype=np.int32)
    seen = []
    word_sets = []
    exact_seen = set()

    def is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
        if norm in exact_seen:
            return True
        idx = len(seen)
        h = np.bincount([ord(c) % 64 for c in norm], minlength=64).astype(np.int32)
        if idx:
            bound = np.minimum(h, hist[:idx]).sum(axis=1)
            for prior in np.flatnonzero(200 * bound > 92 * (sizes[:idx] + len(norm))):
                pwset = word_sets[prior]
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(seen[prior], norm, 0.92):
                    return True
        for prev, pwset, ph, ps in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            if 200 * np.minimum(h, ph).sum() > 92 * (ps + len(norm)):
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(prev, norm, 0.92):
                    return True
        extra_seen.append(norm)
        extra_wsets.append(wset)
        extra_hist.append(h)
        extra_sizes.append(len(norm))
        return False

    def accept_dedup(p, a):
        nonlocal hist, sizes
        norms = [data.key(p), data.key(a)]
        extra_seen, extra_wsets, extra_hist, extra_sizes = [], [], [], []
        for norm in norms:
            wset = set(norm.split())
            for h, hw in zip(held, held_words, strict=True):
                if h in norm:
                    return False
                if (
                    len(hw) > 2
                    and 2 * len(wset & hw) >= 0.6 * (len(wset) + len(hw))
                    and data.similar(h, norm, 0.88)
                ):
                    return False
            if is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
                return False
        for norm, wset, h, size in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            idx = len(seen)
            if idx >= len(hist):
                hist_new = np.zeros((len(hist) * 2, 64), dtype=np.int32)
                hist_new[: len(hist)] = hist
                hist = hist_new
                sizes_new = np.zeros(len(sizes) * 2, dtype=np.int32)
                sizes_new[: len(sizes)] = sizes
                sizes = sizes_new
            hist[idx] = h
            sizes[idx] = size
            seen.append(norm)
            word_sets.append(wset)
            exact_seen.add(norm)
        return True

    def make_row(p, a, family, category, source, revision, ref, rights, extra=None):
        row = {
            "prompt": data.clean(p),
            "answer": data.clean(a),
            "family": family,
            "category": category,
            "source": source,
            "revision": revision,
            "record": ref,
            "rights": rights,
            "language": "en",
            "approved": True,
            "version": VERSION_V4,
        }
        if extra:
            row.update(extra)
        return row

    rows = []
    used_refs = set()

    # 1. Keep curated proof, posts, science titles and science edits.
    extra_selected = {
        k: v
        for k, v in selected.items()
        if k.startswith(("talk/", "title/", "edit/"))
    }
    talk_rows = []
    for r in extra_rows(extra_selected, token, path.parent):
        r["version"] = VERSION_V4
        if r["record"].startswith("talk/"):
            talk_rows.append(r)
        elif accept_dedup(r["prompt"], r["answer"]):
            rows.append(r)
            used_refs.add(r["record"])

    for k, uid, p, a, _ in candidates(files):
        ref = k + "/" + uid
        repo, rev, _, _, license_id = SOURCES[k]
        if k == "no" and "proof/" + uid in selected:
            ref = "proof/" + uid
            a = re.split(r"(?<=\.)\s+", data.clean(a))[0]
            p = selected[ref]["instruction"] + damage(a, 0)
            if is_clean_v3_pair(p, a, min_words=5, max_words=200) and accept_dedup(p, a):
                rows.append(
                    make_row(p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id)
                )
                used_refs.add(ref)
        elif k == "posts" and ref in selected and accept_dedup(p, a):
            rows.append(
                make_row(p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id)
            )
            used_refs.add(ref)

    # 2. Keep balanced EmpatheticDialogues conversational turns.
    talk_rows.sort(key=lambda r: (-len(r["answer"].split()), r["record"]))
    kept_talk = 0
    for r in talk_rows:
        if kept_talk >= talk_cap:
            break
        if len(r["answer"].split()) >= 8 and accept_dedup(r["prompt"], r["answer"]):
            rows.append(r)
            used_refs.add(r["record"])
            kept_talk += 1

    # 3. Length-balanced No Robots + fact-retention Closed QA / Extract.
    nr_repo, nr_rev, _, _, nr_license = SOURCES["no"]
    gen_caps = {"short": 550, "med": 450, "long": 180}
    gen_counts = {"short": 0, "med": 0, "long": 0}
    brain_kept = 0
    for uid, p, a, cat in _no_robots_v4_candidates(files):
        ref = "no/" + uid
        if ref in excluded or "proof/" + uid in selected or ref in used_refs:
            continue
        wc = len(data.key(a).split())
        if cat == "generation":
            bucket = "short" if 8 <= wc <= 45 else "med" if 46 <= wc <= 95 else "long" if 96 <= wc <= 140 else None
            if not bucket or gen_counts[bucket] >= gen_caps[bucket]:
                continue
            min_w, max_w = 8, 140
        elif cat == "brainstorm":
            if brain_kept >= 300:
                continue
            min_w, max_w = 8, 120
        elif cat in ("rewrite", "summarize"):
            min_w, max_w = 8, 140
        elif cat in ("closed_qa", "extract"):
            min_w, max_w = 3, 90
        else:
            min_w, max_w = 8, 120
        if not is_clean_v3_pair(p, a, min_words=min_w, max_words=max_w):
            continue
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"nr-{uid}"
            category = entry["category"] if entry else cat
            rows.append(
                make_row(p, a, family, category, nr_repo, nr_rev, ref, nr_license)
            )
            used_refs.add(ref)
            if cat == "generation":
                gen_counts[bucket] += 1
            elif cat == "brainstorm":
                brain_kept += 1

    # 4. Concise OASST1 human conversations (prefer <= 95 words first).
    oa_repo, oa_rev, _, _, oa_license = SOURCES["oasst"]
    oa_pool = []
    for k, uid, p, a, _ in candidates(files):
        if k != "oasst":
            continue
        ref = "oasst/" + uid
        if ref in excluded or ref in used_refs:
            continue
        if is_clean_v3_pair(p, a, min_words=8, max_words=120):
            oa_pool.append((len(data.key(a).split()), uid, p, a, ref))
    oa_pool.sort(key=lambda x: (x[0] > 95, x[0], x[1]))
    kept_oa = 0
    for _, uid, p, a, ref in oa_pool:
        if kept_oa >= oasst_cap:
            break
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"oasst-{uid}"
            category = entry["category"] if entry else "conversation"
            rows.append(
                make_row(p, a, family, category, oa_repo, oa_rev, ref, oa_license)
            )
            used_refs.add(ref)
            kept_oa += 1

    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def _no_robots_v6_candidates(files):
    import pyarrow.parquet as pq

    for row in pq.read_table(files["no"]).to_pylist():
        msgs = row["messages"]
        if row["category"] in (
            "Generation",
            "Brainstorm",
            "Rewrite",
            "Summarize",
            "Closed QA",
            "Extract",
            "Classify",
            "Chat",
        ) and [m["role"] for m in msgs] == ["user", "assistant"]:
            yield (
                row["prompt_id"],
                msgs[0]["content"],
                msgs[1]["content"],
                row["category"].lower().replace(" ", "_"),
            )


def build_v6(
    files,
    path,
    token=False,
    reserved=(),
    talk_cap=300,
    oasst_cap=900,
    extra_jsonl=None,
):
    """Maximum clean balanced human corpus from the 5 pinned Hub sources + optional Drive JSONL."""
    import numpy as np

    from .benchmark import briefs, cases

    selected = json.loads(Path("data/manifests/writing.json").read_text())
    selected.update(json.loads(Path("data/manifests/extra.json").read_text()))
    excluded = set(json.loads(Path("data/manifests/excluded.json").read_text()))
    for ref in excluded:
        selected.pop(ref, None)

    held = [
        data.key(s)
        for s in briefs + [c["prompt"] for c in cases()] + list(reserved)
    ]
    held_words = [set(h.split()) for h in held]
    cap = 24000
    hist = np.zeros((cap, 64), dtype=np.int32)
    sizes = np.zeros(cap, dtype=np.int32)
    seen, word_sets, exact_seen = [], [], set()

    def is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
        if norm in exact_seen:
            return True
        idx = len(seen)
        h = np.bincount([ord(c) % 64 for c in norm], minlength=64).astype(np.int32)
        if idx:
            bound = np.minimum(h, hist[:idx]).sum(axis=1)
            for prior in np.flatnonzero(200 * bound > 92 * (sizes[:idx] + len(norm))):
                pwset = word_sets[prior]
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(seen[prior], norm, 0.92):
                    return True
        for prev, pwset, ph, ps in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            if 200 * np.minimum(h, ph).sum() > 92 * (ps + len(norm)):
                if (
                    len(wset) > 2
                    and len(pwset) > 2
                    and 2 * len(wset & pwset) < 0.7 * (len(wset) + len(pwset))
                ):
                    continue
                if data.similar(prev, norm, 0.92):
                    return True
        extra_seen.append(norm)
        extra_wsets.append(wset)
        extra_hist.append(h)
        extra_sizes.append(len(norm))
        return False

    def accept_dedup(p, a):
        nonlocal hist, sizes
        norms = [data.key(p), data.key(a)]
        extra_seen, extra_wsets, extra_hist, extra_sizes = [], [], [], []
        for norm in norms:
            wset = set(norm.split())
            for h, hw in zip(held, held_words, strict=True):
                if h in norm:
                    return False
                if (
                    len(hw) > 2
                    and 2 * len(wset & hw) >= 0.6 * (len(wset) + len(hw))
                    and data.similar(h, norm, 0.88)
                ):
                    return False
            if is_dup(norm, wset, extra_seen, extra_wsets, extra_hist, extra_sizes):
                return False
        for norm, wset, h, size in zip(
            extra_seen, extra_wsets, extra_hist, extra_sizes, strict=True
        ):
            idx = len(seen)
            if idx >= len(hist):
                hn = np.zeros((len(hist) * 2, 64), dtype=np.int32)
                hn[: len(hist)] = hist
                hist = hn
                sn = np.zeros(len(sizes) * 2, dtype=np.int32)
                sn[: len(sizes)] = sizes
                sizes = sn
            hist[idx] = h
            sizes[idx] = size
            seen.append(norm)
            word_sets.append(wset)
            exact_seen.add(norm)
        return True

    def make_row(p, a, family, category, source, revision, ref, rights, extra=None):
        row = {
            "prompt": data.clean(p),
            "answer": data.clean(a),
            "family": family,
            "category": category,
            "source": source,
            "revision": revision,
            "record": ref,
            "rights": rights,
            "language": "en",
            "approved": True,
            "version": VERSION_V6,
        }
        if extra:
            row.update(extra)
        return row

    rows, used_refs, talk_rows = [], set(), []
    extra_selected = {
        k: v
        for k, v in selected.items()
        if k.startswith(("talk/", "title/", "edit/"))
    }
    for r in extra_rows(extra_selected, token, path.parent):
        r["version"] = VERSION_V6
        if r["record"].startswith("talk/"):
            talk_rows.append(r)
        elif accept_dedup(r["prompt"], r["answer"]):
            rows.append(r)
            used_refs.add(r["record"])

    for k, uid, p, a, _ in candidates(files):
        ref = k + "/" + uid
        repo, rev, _, _, license_id = SOURCES[k]
        if k == "no" and "proof/" + uid in selected:
            ref = "proof/" + uid
            a = re.split(r"(?<=\.)\s+", data.clean(a))[0]
            p = selected[ref]["instruction"] + damage(a, 0)
            if is_clean_v3_pair(p, a, min_words=5, max_words=220) and accept_dedup(p, a):
                rows.append(
                    make_row(p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id)
                )
                used_refs.add(ref)
        elif k == "posts" and ref in selected and accept_dedup(p, a):
            rows.append(
                make_row(p, a, selected[ref]["family"], selected[ref]["category"], repo, rev, ref, license_id)
            )
            used_refs.add(ref)

    talk_rows.sort(key=lambda r: (-len(r["answer"].split()), r["record"]))
    kept_talk = 0
    for r in talk_rows:
        if kept_talk >= talk_cap:
            break
        if len(r["answer"].split()) >= 8 and accept_dedup(r["prompt"], r["answer"]):
            rows.append(r)
            used_refs.add(r["record"])
            kept_talk += 1

    nr_repo, nr_rev, _, _, nr_license = SOURCES["no"]
    gen_caps = {"short": 900, "med": 900, "long": 450}
    gen_counts = {"short": 0, "med": 0, "long": 0}
    brain_kept = 0
    for uid, p, a, cat in _no_robots_v6_candidates(files):
        ref = "no/" + uid
        if ref in excluded or "proof/" + uid in selected or ref in used_refs:
            continue
        wc = len(data.key(a).split())
        if cat == "generation":
            bucket = "short" if 8 <= wc <= 45 else "med" if 46 <= wc <= 95 else "long" if 96 <= wc <= 180 else None
            if not bucket or gen_counts[bucket] >= gen_caps[bucket]:
                continue
            min_w, max_w = 8, 180
        elif cat == "brainstorm":
            if brain_kept >= 600:
                continue
            min_w, max_w = 8, 150
        elif cat in ("rewrite", "summarize"):
            min_w, max_w = 8, 220
        elif cat in ("closed_qa", "extract", "classify"):
            min_w, max_w = 3, 90
        else:
            min_w, max_w = 8, 150
        if not is_clean_v3_pair(p, a, min_words=min_w, max_words=max_w, max_total=380):
            continue
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"nr-{uid}"
            category = entry["category"] if entry else cat
            rows.append(make_row(p, a, family, category, nr_repo, nr_rev, ref, nr_license))
            used_refs.add(ref)
            if cat == "generation":
                gen_counts[bucket] += 1
            elif cat == "brainstorm":
                brain_kept += 1

    oa_repo, oa_rev, _, _, oa_license = SOURCES["oasst"]
    oa_pool = []
    for k, uid, p, a, _ in candidates(files):
        if k != "oasst":
            continue
        ref = "oasst/" + uid
        if ref in excluded or ref in used_refs:
            continue
        if is_clean_v3_pair(p, a, min_words=8, max_words=180, max_total=380):
            oa_pool.append((len(data.key(a).split()), uid, p, a, ref))
    oa_pool.sort(key=lambda x: (x[0] > 95, x[0], x[1]))
    kept_oa = 0
    for _, uid, p, a, ref in oa_pool:
        if kept_oa >= oasst_cap:
            break
        if accept_dedup(p, a):
            entry = selected.get(ref)
            family = entry["family"] if entry else f"oasst-{uid}"
            category = entry["category"] if entry else "conversation"
            rows.append(make_row(p, a, family, category, oa_repo, oa_rev, ref, oa_license))
            used_refs.add(ref)
            kept_oa += 1

    if extra_jsonl and Path(extra_jsonl).is_file():
        for ln in Path(extra_jsonl).read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            row["version"] = VERSION_V6
            row["approved"] = True
            if is_clean_v3_pair(row["prompt"], row["answer"], 8, 400, 650) and accept_dedup(
                row["prompt"], row["answer"]
            ):
                rows.append(row)

    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def acquire(version, work, home, token=False, reserved=()):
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
    if version == VERSION_V3:
        return build_v3(fetch(token), work / "writing-v3.jsonl", token, reserved=reserved)
    if version == VERSION_V4:
        return build_v4(fetch(token), work / "writing-v4.jsonl", token, reserved=reserved)
    if version == VERSION_V5:
        out = build_v4(fetch(token), work / "writing-v5.jsonl", token, reserved=reserved)
        lines = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
        for r in lines:
            r["version"] = VERSION_V5
        # Optional user-curated public-domain/human creative JSONL from Drive
        extra_file = home / "data" / "creative_extra.jsonl"
        if extra_file.is_file():
            for ln in extra_file.read_text().splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                row["version"] = VERSION_V5
                row["approved"] = True
                if is_clean_v3_pair(row["prompt"], row["answer"], min_words=8, max_words=400, max_total=650):
                    lines.append(row)
        out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in lines))
        return out
    if version == VERSION_V6:
        return build_v6(
            fetch(token),
            work / "writing-v6.jsonl",
            token,
            reserved=reserved,
            extra_jsonl=home / "data" / "creative_extra.jsonl",
        )
    if version == "seed-v1":
        return data.seed_file(Path("data/seed.tsv"), work / "seed.jsonl")
    return home / "data" / f"{version}.jsonl"
