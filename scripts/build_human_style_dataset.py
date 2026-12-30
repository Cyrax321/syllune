"""Build the universal, model-agnostic MIT anti-slop style dataset from 4 pinned GitHub repos.

Sources (all MIT-licensed; jalaalrd/anti-ai-slop-writing excluded — no license):
- blader/humanizer (85.8K stars, MIT)
- hardikpandya/stop-slop (19.9K stars, MIT)
- petergyang/no-ai-slop (14.5K stars, MIT)
- conorbronsdon/avoid-ai-writing (7.1K stars, MIT)

Usage:
    python scripts/build_human_style_dataset.py <source_dir>
"""

import hashlib
import json
import re
import sys
from pathlib import Path

HUMAN_PREFIX = "/human "
REWRITE_PROMPT = (
    "/human Rewrite this in plain, natural human prose without changing any facts, "
    "numbers, quotes, or level of certainty:\n"
)
PRESERVE_PROMPT = (
    "/human Edit this only if it has filler or formulaic AI phrasing; otherwise keep it unchanged:\n"
)


def norm_ws(s):
    lines = [ln.lstrip("> ").strip() for ln in s.replace("\u201c", '"').replace("\u201d", '"').splitlines()]
    return " ".join(" ".join(lines).split())


def _numbers(s):
    return set(re.findall(r"\d+", s))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def extract_quoted(text):
    m = re.search(r'["\u201c]([^"\u201d]{6,})["\u201d]', text)
    return m.group(1).strip() if m else text.strip().strip('"\u201c\u201d')


def build(src_dir, out_dir):
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shas = json.loads((src_dir / "shas.json").read_text())

    pairs = []
    seen = set()

    def add_pair(pid, chosen, rejected, pattern, kind, repo, note=""):
        c, r = norm_ws(chosen), norm_ws(rejected)
        if not c or not r:
            return
        sig = (c.casefold(), r.casefold())
        if sig in seen:
            return
        seen.add(sig)
        prompt = (PRESERVE_PROMPT if kind == "preserve" else REWRITE_PROMPT) + r
        adds_numbers = bool(_numbers(c) - _numbers(r))
        pairs.append(
            {
                "id": pid,
                "prompt": prompt,
                "chosen": c,
                "rejected": r,
                "answer": c,
                "pattern": pattern,
                "kind": kind,
                "fact_safe": not adds_numbers,
                "source": repo,
                "revision": shas[repo],
                "license": "MIT",
                "mode": "human_style",
                "note": note,
            }
        )

    # 1. blader/humanizer: Before/After + Keep pairs from SKILL.md
    hum_txt = (src_dir / "blader__humanizer" / "SKILL.md").read_text()
    current_pat = "general"
    idx = 0
    for block in re.split(r"(?=^### \d+\.)", hum_txt, flags=re.MULTILINE):
        hm = re.match(r"^### \d+\.\s+(.+)", block)
        if hm:
            current_pat = slug(hm.group(1))
        for m in re.finditer(
            r"\*\*Before\*\*\s*\n>\s*(.+?)\n\s*\*\*After\*\*\s*\n>\s*(.+?)(?=\n\n|\n\*\*|\n###|\Z)",
            block,
            re.DOTALL,
        ):
            idx += 1
            add_pair(
                f"humanizer-{idx:02d}",
                m.group(2),
                m.group(1),
                current_pat,
                "rewrite",
                "blader/humanizer",
            )
        for m in re.finditer(
            r"\*\*Keep(?:\s+in\s+[^*]+)?\*\*\s*\n>\s*(.+?)(?=\n\n|\n\*\*|\n###|\Z)",
            block,
            re.DOTALL,
        ):
            idx += 1
            keep_txt = m.group(1)
            add_pair(
                f"humanizer-keep-{idx:02d}",
                keep_txt,
                keep_txt,
                current_pat,
                "preserve",
                "blader/humanizer",
                "valid human phrasing — do not over-edit",
            )

    # 2. hardikpandya/stop-slop: Before/After pairs from references/examples.md
    ss_ex = (src_dir / "hardikpandya__stop-slop" / "references" / "examples.md").read_text()
    for i, m in enumerate(
        re.finditer(
            r"##\s+Example\s+\d+:\s*(.+?)\n+\*\*Before:\*\*\s*\n>\s*\"?(.+?)\"?\s*\n+\*\*After:\*\*\s*\n>\s*\"?(.+?)\"?\s*(?=\n+\*\*Changes|$)",
            ss_ex,
            re.DOTALL,
        ),
        1,
    ):
        add_pair(
            f"stopslop-{i:02d}",
            m.group(3),
            m.group(2),
            slug(m.group(1)),
            "rewrite",
            "hardikpandya/stop-slop",
        )

    # 3. petergyang/no-ai-slop: full-sentence "X" becomes "Y" pairs
    nas_txt = (src_dir / "petergyang__no-ai-slop" / "skills" / "no-ai-slop" / "SKILL.md").read_text()
    for nas_i, m in enumerate(
        re.finditer(r'"([^"]{18,220})"\s+becomes\s+"([^"]{12,220})"', nas_txt), 1
    ):
        bef, aft = m.group(1), m.group(2)
        add_pair(
            f"noaislop-{nas_i:02d}",
            aft,
            bef,
            "anti_slop_rewrite",
            "rewrite",
            "petergyang/no-ai-slop",
        )

    # 4. conorbronsdon/avoid-ai-writing: **Edit:** “...” → “...” pairs
    aaw_txt = (src_dir / "conorbronsdon__avoid-ai-writing" / "references" / "patterns.md").read_text()
    aaw_i = 0
    for m in re.finditer(r"\*\*Edit:\*\*\s*(.+?)\s*(?:\u2192|->)\s*(.+)", aaw_txt):
        bef_raw, aft_raw = m.group(1), m.group(2)
        bef, aft = extract_quoted(bef_raw), extract_quoted(aft_raw)
        if len(bef.split()) >= 4 and len(aft.split()) >= 3:
            aaw_i += 1
            add_pair(
                f"avoidai-{aaw_i:02d}",
                aft,
                bef,
                "editorial_decision",
                "rewrite",
                "conorbronsdon/avoid-ai-writing",
            )

    # --- Unified anti-slop rules & lexicon ---
    ss_ph = (src_dir / "hardikpandya__stop-slop" / "references" / "phrases.md").read_text()

    def bullets_under(txt, heading):
        m = re.search(rf"##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##\s+|\Z)", txt, re.DOTALL)
        if not m:
            return []
        return [
            ln.strip().lstrip("-").strip().strip('"').rstrip(".")
            for ln in m.group(1).splitlines()
            if ln.strip().startswith("- ")
        ]

    # Banned words union across no-ai-slop + humanizer + stop-slop
    nas_banned_m = re.search(r"Banned outright:\s*(.+?)\.", nas_txt)
    nas_banned = [w.strip().lower() for w in nas_banned_m.group(1).split(",")] if nas_banned_m else []
    base_banned = [
        "delve", "tapestry", "landscape", "beacon", "testament", "vibrant",
        "pivotal", "crucial", "robust", "paramount", "game-changing", "game changer",
        "unprecedented", "foster", "underscore", "enhance", "intricate", "realm",
        "multifaceted", "catalyst", "nexus", "seamlessly", "ever-evolving",
        "navigate the complexities", "additionally", "enduring", "meaningful",
        "quietly", "showcase", "nestled", "breathtaking", "groundbreaking",
        "leverage", "utilize", "facilitate", "empower", "streamline", "cutting-edge",
        "paradigm shift", "meticulous", "transformative", "elevate", "embark",
        "supercharge", "harness",
    ]
    banned_words = sorted(set(base_banned + nas_banned))

    # Jargon replacements table from stop-slop
    jargon = {}
    for m in re.finditer(r"^\|\s*([^|-][^|]+?)\s*\|\s*([^|]+?)\s*\|$", ss_ph, re.MULTILINE):
        k, v = m.group(1).strip(), m.group(2).strip()
        if k.lower() != "avoid":
            jargon[k] = v

    # Pattern catalog (56 items) from conorbronsdon/avoid-ai-writing/docs/pattern-examples.md
    pe_txt = (src_dir / "conorbronsdon__avoid-ai-writing" / "docs" / "pattern-examples.md").read_text()
    catalog = [
        {"id": int(m.group(1)), "pattern": m.group(2).strip(), "example_tell": m.group(3).strip(), "guidance": m.group(4).strip()}
        for m in re.finditer(r"^\|\s*(\d+)\s*\|\s*\*\*([^*]+)\*\*\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|$", pe_txt, re.MULTILINE)
    ]

    rules = {
        "sources": [
            {"repo": "blader/humanizer", "revision": shas["blader/humanizer"], "license": "MIT", "stars_snapshot": 85814},
            {"repo": "hardikpandya/stop-slop", "revision": shas["hardikpandya/stop-slop"], "license": "MIT", "stars_snapshot": 19890},
            {"repo": "petergyang/no-ai-slop", "revision": shas["petergyang/no-ai-slop"], "license": "MIT", "stars_snapshot": 14474},
            {"repo": "conorbronsdon/avoid-ai-writing", "revision": shas["conorbronsdon/avoid-ai-writing"], "license": "MIT", "stars_snapshot": 7110},
        ],
        "excluded": [
            {"repo": "jalaalrd/anti-ai-slop-writing", "reason": "No open-source license detected (SPDX: NONE)"}
        ],
        "banned_words": banned_words,
        "throat_clearing_openers": bullets_under(ss_ph, "Throat-Clearing Openers"),
        "emphasis_crutches": bullets_under(ss_ph, "Emphasis Crutches"),
        "meta_commentary": bullets_under(ss_ph, "Meta-Commentary"),
        "vague_declaratives": bullets_under(ss_ph, "Vague Declaratives"),
        "jargon_replacements": jargon,
        "empty_phrases": [
            "it's worth noting", "it's important to note", "at the end of the day",
            "when it comes to", "at its core", "in today's world", "in today's fast-paced",
            "in the age of", "in the world of", "the reality is", "the truth is",
            "in terms of", "with regard to", "in order to", "going forward",
            "in this article", "let's dive in", "in conclusion,", "ultimately, this",
        ],
        "pattern_catalog": catalog,
    }

    pairs_path = out_dir / "style_pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in pairs))
    rules_path = out_dir / "anti_slop_rules.json"
    rules_path.write_text(json.dumps(rules, indent=2, ensure_ascii=False) + "\n")

    summary = {
        "total_pairs": len(pairs),
        "rewrite_pairs": sum(p["kind"] == "rewrite" for p in pairs),
        "preserve_pairs": sum(p["kind"] == "preserve" for p in pairs),
        "banned_words": len(banned_words),
        "pattern_catalog": len(catalog),
        "pairs_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
        "rules_sha256": hashlib.sha256(rules_path.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/build_human_style_dataset.py <scratch_src_dir>")
    build(sys.argv[1], Path("data/human_style"))
