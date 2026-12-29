"""Offline checks for draft review. These signals cannot establish authorship."""

import re
from collections import Counter
from functools import lru_cache

from harper import Linter

from .expanded import JFLEG, parquet


@lru_cache(maxsize=1)
def checker():
    return Linter()


def flags(text):
    return [
        {"kind": f.lint_kind, "text": f.problem_text, "message": f.message}
        for f in checker().lint(text)
    ]


def numbers(text):
    return Counter(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*%?", text))


def science_check(source, output):
    concerns = []
    if numbers(source) != numbers(output):
        concerns.append("Check changed numbers, signs or percentages.")
    if re.search(
        r"\b(may|might|could|suggests?|uncertain|association|associated|correlation|correlated)\b",
        source,
        re.IGNORECASE,
    ) and not re.search(
        r"\b(may|might|could|suggests?|uncertain|association|associated|correlation|correlated|linked)\b",
        output,
        re.IGNORECASE,
    ):
        concerns.append("Check whether uncertainty was lost.")
    if re.search(
        r"\b(causes?|caused|proves?|proved)\b", output, re.IGNORECASE
    ) and not re.search(r"\b(causes?|caused|proves?|proved)\b", source, re.IGNORECASE):
        concerns.append("Check for a new causal or definitive claim.")
    if re.search(r"\b(?:not|no|never)\b", source, re.IGNORECASE) and not re.search(
        r"\b(?:not|no|never)\b|n['’]t\b", output, re.IGNORECASE
    ):
        concerns.append("Check for lost negation.")
    return concerns


def extra_cases():
    for i, (post, word) in enumerate(
        [
            ("I finally finished my first quilt after two years.", "quilt"),
            ("My balcony tomatoes survived the heatwave.", "tomatoes"),
        ]
    ):
        yield {
            "id": f"comment-{i}",
            "prompt": f"Leave a short friendly comment under 20 words. Include the word {word}. No hashtags. Post: {post}",
            "required": word,
            "cap": 19,
        }
    for i, source in enumerate(
        [
            "Among 82 participants, sleep duration was associated with attention scores. The study did not establish causality.",
            "The mean error fell from 8.4% to 6.1% in 3 trials. The improvement may reflect sampling variation.",
            "The 95% confidence interval ranged from -0.4 to 1.2. The results did not rule out a null effect.",
        ]
    ):
        yield {
            "id": f"science-{i}",
            "prompt": "Edit this research summary for clarity in under 40 words. Preserve every number, sign, qualification and negation. Return only the revised text. "
            + source,
            "source_text": source,
            "cap": 39,
        }


def grammar_cases(token=False):
    rows = parquet(JFLEG, token)
    for i in [29, 30, 40, 50, 58, 70, 76, 78]:
        row = rows[i]
        yield {
            "id": f"jfleg-{i}",
            "prompt": "Correct the grammar and spelling. Return only the corrected sentence. "
            + row["sentence"].strip(),
            "references": row["corrections"],
            "cap": 64,
        }


def normalize(text):
    return re.sub(r"\s+([.,?!;:])", r"\1", " ".join(text.replace("’", "'").split()))


def evidence(row):
    text = row["answer"]
    result = {"lint_count": len(flags(text))}
    if "references" in row:
        result["reference_match"] = normalize(text) in {
            normalize(r) for r in row["references"]
        }
    if "source_text" in row:
        result["science_warnings"] = science_check(row["source_text"], text)
    return result


def reserved_text(grammar):
    for case in grammar:
        yield case["prompt"].split("sentence. ", 1)[1]
        yield from case["references"]
