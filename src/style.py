"""Anti-slop writing-craft metrics, /human control-token tagging, and universal dataset loader.

Loads the MIT-licensed rules and pairs compiled in data/human_style/ from:
- blader/humanizer (MIT)
- hardikpandya/stop-slop (MIT)
- petergyang/no-ai-slop (MIT)
- conorbronsdon/avoid-ai-writing (MIT)

Focused strictly on prose clarity, specificity, rhythm variety, and cutting
formulaic filler — not on detector evasion.
"""

import json
import re
import statistics
from pathlib import Path

HUMAN_PREFIX = "/human "
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "human_style"

SYSTEM_SKILL = (
    "Write like a direct, thoughtful human editor. "
    "Cut filler, throat-clearing openers, and tidy wrap-ups. "
    "Avoid cliché buzzwords (delve, tapestry, landscape, beacon, testament, vibrant, "
    "pivotal, crucial, robust, game-changing, unprecedented, foster, underscore, realm). "
    "Avoid binary-contrast setups ('not just X, it's Y'), forced triplets, false ranges, "
    "inflated significance, and overuse of em dashes. "
    "Prefer concrete nouns, active voice, varied sentence lengths, and exact given facts."
)

_DEFAULT_SLOP_WORDS = (
    "delve", "tapestry", "landscape", "beacon", "testament", "vibrant",
    "pivotal", "crucial", "robust", "paramount", "game-changing", "unprecedented",
    "foster", "underscore", "enhance", "intricate", "realm", "multifaceted",
    "catalyst", "nexus", "seamlessly", "ever-evolving", "navigate the complexities",
)


def _load_banned_words():
    rules_path = DATA_DIR / "anti_slop_rules.json"
    if rules_path.is_file():
        return tuple(json.loads(rules_path.read_text())["banned_words"])
    return _DEFAULT_SLOP_WORDS


SLOP_WORDS = _load_banned_words()

SLOP_LEXICON_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in SLOP_WORDS) + r")(?:s|ed|ing)?\b",
    re.IGNORECASE,
)

STRUCTURAL_PATTERNS = {
    "binary_contrast": re.compile(
        r"\b(?:it(?:'s| is) not (?:just|only|merely) [^.!?]{3,60}[;,\u2014-]+ ?it(?:'s| is)|"
        r"not only [^.!?]{3,60} but also|"
        r"far from being [^.!?]{3,50}, ?it)\b",
        re.IGNORECASE,
    ),
    "throat_clearing": re.compile(
        r"(?:^|[.!?]\s+)(?:in today(?:'s|s) fast[- ]paced|"
        r"it(?:'s| is) (?:important|worth) (?:to note|noting)|"
        r"here(?:'s| is) the thing[:\s]|"
        r"at its core,|fundamentally,|in conclusion,|overall,|ultimately, this)",
        re.IGNORECASE,
    ),
    "meta_commentary": re.compile(
        r"\b(?:let(?:'s| us) (?:dive|explore)|now, let(?:'s| us)|"
        r"here(?:'s| is) why (?:it|that) matters|what nobody tells you|"
        r"let that sink in)\b",
        re.IGNORECASE,
    ),
    "false_agency": re.compile(
        r"\b(?:the data (?:reveals|tells us|speaks)|"
        r"this tool empowers|"
        r"the market rewards)\b",
        re.IGNORECASE,
    ),
    "false_range": re.compile(
        r"\bfrom\s+(?:intimate|humble|small|the\s+big\s+bang|local)\s+[^.!?]{2,40}\s+to\s+[^.!?]{2,40}\b",
        re.IGNORECASE,
    ),
    "inflated_significance": re.compile(
        r"\b(?:pivotal moment in the history of|enduring legacy|"
        r"reflects broader trends|played a crucial role in shaping|"
        r"stands as a testament|marks a pivotal moment)\b",
        re.IGNORECASE,
    ),
    "rule_of_three": re.compile(
        r"\b[a-z]{4,}(?:ive|able|ible|ful|ous|al|ic|ing),\s+"
        r"[a-z]{4,}(?:ive|able|ible|ful|ous|al|ic|ing),?\s+and\s+"
        r"[a-z]{4,}(?:ive|able|ible|ful|ous|al|ic|ing)\b",
        re.IGNORECASE,
    ),
    "assistant_boilerplate": re.compile(
        r"\b(?:as an ai|i(?:'m| am) an ai|language model|great question(?=[!.])|i hope this helps)\b",
        re.IGNORECASE,
    ),
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def audit(text):
    """Return quantitative anti-slop style and cadence metrics for a text sample."""
    cleaned = text.strip()
    words = re.findall(r"\b[\w'-]+\b", cleaned)
    n_words = len(words)
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    sent_lens = [len(re.findall(r"\b[\w'-]+\b", s)) for s in sentences]
    sent_std = statistics.pstdev(sent_lens) if len(sent_lens) >= 2 else 0.0

    slop_hits = [m.group(0).lower() for m in SLOP_LEXICON_RE.finditer(cleaned)]
    anti_patterns = {
        name: len(pattern.findall(cleaned))
        for name, pattern in STRUCTURAL_PATTERNS.items()
    }
    total_anti = sum(anti_patterns.values())
    em_dashes = cleaned.count("\u2014")
    bold_spans = len(re.findall(r"\*\*[^*]+\*\*", cleaned))

    slop_per_1k = (1000.0 * len(slop_hits) / n_words) if n_words else 0.0
    em_per_100 = (100.0 * em_dashes / n_words) if n_words else 0.0
    is_clean = (
        len(slop_hits) == 0
        and total_anti == 0
        and em_per_100 <= 1.5
        and bold_spans <= 2
    )
    return {
        "words": n_words,
        "sentences": len(sentences),
        "sentence_len_std": round(sent_std, 2),
        "slop_hits": slop_hits,
        "slop_per_1k": round(slop_per_1k, 2),
        "em_dash_count": em_dashes,
        "em_dash_per_100w": round(em_per_100, 2),
        "bold_spans": bold_spans,
        "anti_patterns": anti_patterns,
        "anti_pattern_total": total_anti,
        "is_clean_human_style": is_clean,
    }


def summarize_style(texts):
    """Aggregate audit() metrics across a collection of model outputs."""
    audits = [audit(t) for t in texts if t and t.strip()]
    if not audits:
        return {}
    total_words = sum(a["words"] for a in audits)
    total_slop = sum(len(a["slop_hits"]) for a in audits)
    total_anti = sum(a["anti_pattern_total"] for a in audits)
    total_em = sum(a["em_dash_count"] for a in audits)
    return {
        "count": len(audits),
        "clean_style_pct": round(
            100.0 * sum(a["is_clean_human_style"] for a in audits) / len(audits), 1
        ),
        "slop_per_1k": round(1000.0 * total_slop / max(1, total_words), 2),
        "anti_pattern_hits": total_anti,
        "em_dash_per_100w": round(100.0 * total_em / max(1, total_words), 2),
        "mean_sentence_std": round(
            statistics.mean(a["sentence_len_std"] for a in audits), 2
        ),
    }


def load_style_pairs(strict_facts=True, include_preserve=True):
    """Load universal MIT anti-slop pairs from data/human_style/style_pairs.jsonl."""
    path = DATA_DIR / "style_pairs.jsonl"
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if strict_facts:
        rows = [r for r in rows if r.get("fact_safe", True)]
    if not include_preserve:
        rows = [r for r in rows if r.get("kind") != "preserve"]
    return rows


def wrap_human_rows(rows, min_words=12, min_sent_std=1.5):
    """Create /human-prefixed control-token training rows from clean human prose.

    Preserves all facts and original targets; only selects human rows that
    satisfy the anti-slop style and cadence thresholds.
    """
    out = []
    for r in rows:
        p = r["prompt"].strip()
        if p.startswith(HUMAN_PREFIX.strip()):
            continue
        metrics = audit(r["answer"])
        if metrics["words"] < min_words or not metrics["is_clean_human_style"]:
            continue
        if metrics["sentences"] >= 3 and metrics["sentence_len_std"] < min_sent_std:
            continue
        out.append(
            {
                **r,
                "prompt": HUMAN_PREFIX + p,
                "mode": "human_style",
                "record": f"human/{r.get('record', r.get('family', 'row'))}",
            }
        )
    return out
