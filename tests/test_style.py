from src import style


def test_audit_detects_slop_and_clean_prose():
    sloppy = (
        "In today's fast-paced world, it's important to note that we should delve into "
        "a vibrant tapestry of innovation. It's not just a tool; it's a testament to "
        "progress — let's dive in — this tool empowers everyone."
    )
    res = style.audit(sloppy)
    assert not res["is_clean_human_style"]
    assert {"delve", "vibrant", "tapestry", "testament"}.issubset(set(res["slop_hits"]))
    assert res["anti_patterns"]["binary_contrast"] >= 1
    assert res["anti_patterns"]["throat_clearing"] >= 1
    assert res["anti_patterns"]["meta_commentary"] >= 1
    assert res["anti_patterns"]["false_agency"] >= 1
    assert res["em_dash_count"] == 2

    clean = (
        "We opened early. By nine, every loaf of rye on the front rack was gone, "
        "and two regulars waited by the door with coffee cups while the oven cooled."
    )
    ok = style.audit(clean)
    assert ok["is_clean_human_style"]
    assert ok["slop_hits"] == []
    assert ok["anti_pattern_total"] == 0
    assert ok["sentence_len_std"] > 3.0


def test_wrap_human_rows_and_summary():
    rows = [
        {
            "prompt": "Write about a morning bakery.",
            "answer": (
                "We opened early. By nine, every loaf of rye on the front rack was gone, "
                "and two regulars waited by the door with coffee cups while the oven cooled."
            ),
            "record": "r1",
            "family": "f1",
        },
        {
            "prompt": "Write about software.",
            "answer": "In conclusion, let's dive into this vibrant, pivotal tapestry of seamless innovation.",
            "record": "r2",
            "family": "f2",
        },
    ]
    wrapped = style.wrap_human_rows(rows)
    assert len(wrapped) == 1
    assert wrapped[0]["prompt"].startswith(style.HUMAN_PREFIX)
    assert wrapped[0]["mode"] == "human_style"

    agg = style.summarize_style([r["answer"] for r in rows])
    assert agg["count"] == 2
    assert agg["clean_style_pct"] == 50.0
    assert agg["slop_per_1k"] > 0


def test_extra_patterns_and_universal_dataset():
    slop = (
        "From intimate local gatherings to global movements, this marks a pivotal moment "
        "in the history of innovative, transformative, and groundbreaking tools. Great question!"
    )
    res = style.audit(slop)
    assert res["anti_patterns"]["false_range"] >= 1
    assert res["anti_patterns"]["inflated_significance"] >= 1
    assert res["anti_patterns"]["rule_of_three"] >= 1
    assert res["anti_patterns"]["assistant_boilerplate"] >= 1

    all_pairs = style.load_style_pairs(strict_facts=False)
    safe_pairs = style.load_style_pairs(strict_facts=True)
    assert len(all_pairs) == 55
    assert 48 <= len(safe_pairs) < len(all_pairs)
    assert all(p["license"] == "MIT" for p in all_pairs)
    assert all(p["prompt"].startswith(style.HUMAN_PREFIX) for p in all_pairs)
