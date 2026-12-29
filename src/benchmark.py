import json
import re
import statistics
import sys
from pathlib import Path

import torch
import yaml

from . import quality
from .inference import generate, load

briefs = [
    "Our bakery sold out of rye by 9 am.",
    "I repaired my grandfather's radio and heard the weather forecast.",
    "We lost a client after sending three conflicting estimates.",
    "Our library now lends sewing machines on Fridays.",
    "A rainstorm moved the concert into a parking garage.",
    "My first pottery class produced a crooked blue bowl.",
    "Two neighbors turned an empty lot into a chess club.",
    "I cut our Monday meeting from 60 minutes to 15.",
    "The night ferry now takes bicycles for free.",
    "I returned to running with a single lap around the block.",
]
tasks = [
    (
        "linkedin",
        "Write a reflective LinkedIn post under 55 words. Avoid hashtags.",
        54,
    ),
    ("x", "Write one wry X post under 24 words.", 23),
    (
        "thread",
        "Write a two-post X thread, one post per line. Use at most 40 words total.",
        40,
    ),
    ("caption", "Write one warm Instagram caption under 20 words. No hashtags.", 19),
    (
        "hooks",
        "Give three distinct hooks, one per line. Use at most 27 words total.",
        27,
    ),
    (
        "video",
        "Write a YouTube title and description on separate lines. Use at most 35 words.",
        35,
    ),
    (
        "ad",
        "Pitch a newsletter story about this in at most 18 words. End with a question.",
        18,
    ),
    ("story", "Write a fictional scene with dialogue in at most 50 words.", 50),
    ("rewrite", "Rewrite this as a casual text to a friend under 25 words.", 24),
    (
        "voice",
        "Turn these notes into a thoughtful first-person personal brand post under 38 words.",
        37,
    ),
]


def cases():
    for name, task, n in tasks:
        for i, brief in enumerate(briefs):
            yield {"id": f"{name}-{i}", "prompt": task + " " + brief, "cap": n}
    yield {
        "id": "text-0",
        "prompt": "Reply to a friend who asks if you can help them move. You can come after lunch. Keep it casual and under 18 words.",
        "cap": 17,
    }
    yield {
        "id": "tone-0",
        "prompt": "Make this message warmer without losing the deadline. Keep it under 24 words. Send me the slides by Friday or I cannot rehearse.",
        "cap": 23,
    }
    for name, prompt, cap, anchors in [
        (
            "email",
            "Write a professional email under 55 words to Jules. Request the revised budget by noon Thursday. Explain that the board meets Friday. Include a subject line.",
            54,
            ["Jules", "budget", "noon", "Thursday", "Friday"],
        ),
        (
            "paraphrase",
            "Paraphrase in plain English without changing the meaning. Keep it under 25 words. Access is restricted to members until April, when the public may enter.",
            24,
            ["members", "April", "public"],
        ),
        (
            "notes",
            "Turn these rough notes into a clear update for volunteers under 40 words. Sat cleanup / bring gloves / meet by west gate / rain moves start from 8 to 10.",
            39,
            ["gloves", "west gate", "8", "10"],
        ),
        (
            "titles",
            "Give three distinct titles, one per line, for an essay on learning patience from night photography. Use at most 24 words total.",
            24,
            [],
        ),
        (
            "email",
            "In under 45 words, politely decline a vendor demo. We renewed our contract through October. Do not promise another meeting.",
            44,
            ["October"],
        ),
        (
            "paraphrase",
            "Rewrite this in under 20 words. Preserve the exception. Returns are accepted within 14 days except for custom orders.",
            19,
            ["14", "custom"],
        ),
        (
            "notes",
            "Polish these notes into a client update under 40 words. Design approved / waiting for print sample / delivery date still unconfirmed.",
            39,
            ["design", "sample"],
        ),
        (
            "titles",
            "Write three distinct video titles, one per line, about restoring an abandoned rooftop garden. Use at most 25 words total.",
            25,
            [],
        ),
    ]:
        yield {
            "id": f"{name}-{anchors[0].lower() if anchors else str(cap)}",
            "prompt": prompt,
            "cap": cap,
            "anchors": anchors,
        }
    yield from quality.extra_cases()
    for i, (prompt, target) in enumerate(
        [
            ('Return only the last word of "cold red tea".', "tea"),
            ("What is 7 plus 5? Reply with digits only.", "12"),
            ("Write the opposite of hot. One word.", "cold"),
            ("Reply only with the second item in apple, plum, pear.", "plum"),
            ("Extract the number from Room 84. Digits only.", "84"),
        ]
    ):
        yield {"id": f"control-{i}", "prompt": prompt, "target": target}


def metrics(row):
    s = row["answer"]
    words = re.findall(r"\b\w+\b", s.lower())
    grams = list(zip(words, words[1:], words[2:]))
    name = row["id"].split("-")[0]
    ok = bool(words) and len(words) <= row.get("cap", 100)
    if name in ("caption", "linkedin"):
        ok &= "#" not in s
    if name in ("thread", "hooks", "video"):
        ok &= len([l for l in s.splitlines() if l.strip()]) == (
            3 if name == "hooks" else 2
        )
    if name == "titles":
        ok &= (
            len({line.strip().casefold() for line in s.splitlines() if line.strip()})
            == 3
        )
    if row["id"] == "email-jules":
        ok &= bool(re.search(r"(?im)^subject:", s))
    if name == "ad":
        ok &= s.endswith("?")
    if name == "comment":
        ok &= row["required"] in words and "#" not in s
    if name == "control":
        ok = s.casefold() == row["target"]
    return {
        **quality.evidence(row),
        "missing_anchors": [
            w
            for w in row.get("anchors", [])
            if not re.search(r"\b" + re.escape(w) + r"\b", s, re.IGNORECASE)
        ],
        "format_ok": ok,
        "words": len(words),
        "repeat3": 1 - len(set(grams)) / len(grams) if grams else 0,
    }


def run(m, t, name, path, limit, quick=False, grammar=()):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    rows = []
    for c in [*cases(), *grammar]:
        if (
            quick
            and not c["id"].startswith(("comment-", "science-", "jfleg-"))
            and c["id"]
            not in {
                "text-0",
                "tone-0",
                "email-jules",
                "paraphrase-members",
                "notes-gloves",
                "titles-24",
            }
            and c["id"] not in {f"{task[0]}-{i}" for i, task in enumerate(tasks)}
        ):
            continue
        if quick and "target" in c:
            continue
        p = path / (c["id"] + ".json")
        if not p.exists():
            r = {**c, **generate(m, t, c["prompt"], name == "base", limit)}
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({**r, **metrics(r)}))
            tmp.replace(p)
        r = json.loads(p.read_text())
        assert r["prompt"] == c["prompt"]
        rows.append(r)
    return rows


def summary(rows):
    a = [r for r in rows if "target" not in r and "references" not in r]
    return {
        "count": len(a),
        "writing_outputs_flagged": sum(bool(r["lint_count"]) for r in a),
        "grammar_reference_matches": sum(r.get("reference_match", False) for r in rows),
        "grammar_cases": sum("references" in r for r in rows),
        "science_flagged": sum(bool(r.get("science_warnings")) for r in rows),
        "science_cases": sum("science_warnings" in r for r in rows),
        "anchor_cases": sum(bool(r.get("anchors")) for r in a),
        "missing_anchor_cases": sum(bool(r.get("missing_anchors")) for r in a),
        "format_pass": sum(r["format_ok"] for r in a),
        "controls": sum(r["format_ok"] for r in rows if "target" in r),
        "mean_words": statistics.mean(r["words"] for r in a),
        "repetition": statistics.mean(r["repeat3"] for r in a),
        "eos": sum(r["ended"] for r in a),
        "tokens_s": sum(r["tokens"] for r in a) / sum(r["seconds"] for r in a),
        "unique": len({r["answer"] for r in a}),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    for name in ("instruction", "base"):
        pair = (
            cfg["models"][name]
            if len(sys.argv) == 1
            else (sys.argv[1] + ("-Base" if name == "base" else ""), None)
        )
        m, t = load(pair)
        print(
            name,
            summary(run(m, t, name, "outputs/v4/" + name, cfg["max_new_tokens"])),
            flush=True,
        )
        del m
