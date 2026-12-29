"""Publication-grade comparison tables, paired McNemar stats, and vector plots."""

import json
import math
import sys
from pathlib import Path

import numpy as np

# Colorblind-safe Okabe-Ito palette
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b, c):
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * cdf)


def latest_candidate_dir(run_dir):
    dirs = [d for d in run_dir.iterdir() if d.is_dir() and (d / "blind.json").exists()]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def load_rows(folder):
    rows = {}
    for fp in sorted(folder.glob("*.json")):
        if fp.name in ("blind.json", "key-private.json"):
            continue
        r = json.loads(fp.read_text())
        rows[r["id"]] = r
    return rows


def summarize_subset(rows, ids):
    sub = [rows[i] for i in ids if i in rows]
    a = [r for r in sub if "target" not in r and "references" not in r]
    n = len(a)
    if n == 0:
        return None
    return {
        "n": n,
        "format_pass": sum(r["format_ok"] for r in a),
        "lint_flagged": sum(bool(r.get("lint_count")) for r in a),
        "jfleg_match": sum(r.get("reference_match", False) for r in sub if "references" in r),
        "jfleg_total": sum("references" in r for r in sub),
        "sci_flagged": sum(bool(r.get("science_warnings")) for r in sub if "science_warnings" in r),
        "sci_total": sum("science_warnings" in r for r in sub),
        "miss_anchor": sum(bool(r.get("missing_anchors")) for r in a if r.get("anchors")),
        "anchor_total": sum(bool(r.get("anchors")) for r in a),
        "mean_words": float(np.mean([r["words"] for r in a])),
        "rep": float(np.mean([r["repeat3"] for r in a])),
        "eos": sum(r["ended"] for r in a),
    }


def compare(base_dir):
    import matplotlib.pyplot as plt

    base_dir = Path(base_dir)
    runs = {}
    for p in sorted(base_dir.iterdir()):
        if not (p.is_dir() and (p / "training.json").exists()):
            continue
        cand = latest_candidate_dir(p)
        runs[p.name] = {
            "path": p,
            "tr": json.loads((p / "training.json").read_text()),
            "sel": json.loads((p / "selection.json").read_text()) if (p / "selection.json").exists() else {},
            "hist": json.loads((p / "history.json").read_text()) if (p / "history.json").exists() else [],
            "exp": json.loads((p / "export.json").read_text()) if (p / "export.json").exists() else {},
            "hub": json.loads((p / "hub.json").read_text()) if (p / "hub.json").exists() else {},
            "tuned_rows": load_rows(cand) if cand else {},
            "inst_rows": load_rows(p / "instruction") if (p / "instruction").is_dir() else {},
            "base_rows": load_rows(p / "base") if (p / "base").is_dir() else {},
        }
    if not runs:
        raise FileNotFoundError(f"No completed runs found under {base_dir}")

    # Shared apples-to-apples subset across all tuned runs
    shared_ids = set.intersection(*(set(d["tuned_rows"]) for d in runs.values() if d["tuned_rows"]))
    ref_name = max(runs, key=lambda k: len(runs[k]["inst_rows"]))
    ref = runs[ref_name]

    print(f"=== Table 1: Strict shared subset ({len(shared_ids)} total IDs) ===")
    hdr = f"{'Model':26s} {'N':>3s} {'Format':>12s} {'Lint%':>7s} {'JFLEG':>6s} {'Sci':>5s} {'MissA':>6s} {'Words':>6s} {'Rep':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for label, rdict in [("base", ref["base_rows"]), ("instruction", ref["inst_rows"])] + [
        (name, d["tuned_rows"]) for name, d in runs.items()
    ]:
        s = summarize_subset(rdict, shared_ids)
        if not s:
            continue
        fmt_s = f"{s['format_pass']}/{s['n']} ({100*s['format_pass']/s['n']:.0f}%)"
        print(
            f"{label:26s} {s['n']:3d} {fmt_s:>12s} {100*s['lint_flagged']/s['n']:6.1f}% "
            f"{s['jfleg_match']}/{s['jfleg_total']:<4d} {s['sci_flagged']}/{s['sci_total']:<3d} "
            f"{s['miss_anchor']}/{s['anchor_total']:<4d} {s['mean_words']:6.1f} {s['rep']:6.3f}"
        )

    print(f"\n=== Table 2: Full benchmark (ref: {ref_name}, Wilson 95% CI on format%) ===")
    for label, s, ev, id_s in [
        ("base", ref["tr"]["scores"]["base"], "-", "-"),
        ("instruction", ref["tr"]["scores"]["instruction"], "-", "-"),
    ] + [
        (
            name,
            d["tr"]["scores"]["tuned"],
            f"{d['sel']['eval_loss']:.4f}" if "eval_loss" in d["sel"] else "-",
            f"{sum(x['pass'] for x in d['exp'].get('identity_probes', []))}/{len(d['exp'].get('identity_probes', []))}"
            if d["exp"].get("identity_probes")
            else "-",
        )
        for name, d in runs.items()
    ]:
        n = s["count"]
        lo, hi = wilson_ci(s["format_pass"], n)
        print(
            f"{label:22s} n={n:3d} fmt={100*s['format_pass']/n:5.1f}% [{100*lo:.1f},{100*hi:.1f}] "
            f"ctrl={s['controls']}/5 lint={100*s['writing_outputs_flagged']/n:4.1f}% "
            f"jfleg={s['grammar_reference_matches']}/{s['grammar_cases']} "
            f"sci={s['science_flagged']}/{s['science_cases']} missA={s['missing_anchor_cases']}/{s['anchor_cases']} "
            f"w={s['mean_words']:5.1f} rep={s['repetition']:.3f} eval={ev} id={id_s}"
        )

    print("\n=== Paired McNemar (format_pass: tuned vs instruction) ===")
    for name, d in runs.items():
        common = [
            i for i in (set(d["tuned_rows"]) & set(d["inst_rows"]))
            if "target" not in d["tuned_rows"][i] and "references" not in d["tuned_rows"][i]
        ]
        b = sum(d["tuned_rows"][i]["format_ok"] and not d["inst_rows"][i]["format_ok"] for i in common)
        c = sum(not d["tuned_rows"][i]["format_ok"] and d["inst_rows"][i]["format_ok"] for i in common)
        print(f"  {name:22s}: wins={b}, losses={c}, n={len(common)}, exact p={mcnemar_exact_p(b, c):.4g}")

    # Publication-ready 2x2 figure (PDF + SVG + 300 DPI PNG)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.suptitle("Syllune Ablation Study: Base vs Instruction vs LoRA Iterations", fontsize=13, fontweight="bold")

    # (A) Loss curves
    ax = axes[0, 0]
    for idx, (name, d) in enumerate(runs.items()):
        col = PALETTE[idx % len(PALETTE)]
        tx = [r["step"] for r in d["hist"] if "loss" in r]
        ty = [r["loss"] for r in d["hist"] if "loss" in r]
        ex = [r["step"] for r in d["hist"] if "eval_loss" in r]
        ey = [r["eval_loss"] for r in d["hist"] if "eval_loss" in r]
        if tx:
            ax.plot(tx, ty, color=col, alpha=0.28, linewidth=1.2)
        if ex:
            ax.plot(ex, ey, color=col, marker="o", linewidth=2.0, markersize=4.5, label=f"{name} eval")
    ax.set_title("A. Validation Loss Trajectory")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8.5)

    # Series for B, C, D
    labels = ["base", "instruction"] + list(runs.keys())
    series = [ref["tr"]["scores"]["base"], ref["tr"]["scores"]["instruction"]] + [
        d["tr"]["scores"]["tuned"] for d in runs.values()
    ]
    x = np.arange(len(labels))
    w = 0.25

    # (B) Format pass % with 95% Wilson CI + Lint-clean %
    ax = axes[0, 1]
    fmt_vals = [100 * s["format_pass"] / s["count"] for s in series]
    fmt_err = np.array([
        [
            fmt_vals[i] - 100 * wilson_ci(s["format_pass"], s["count"])[0],
            100 * wilson_ci(s["format_pass"], s["count"])[1] - fmt_vals[i],
        ]
        for i, s in enumerate(series)
    ]).T
    lint_clean = [100 * (1 - s["writing_outputs_flagged"] / s["count"]) for s in series]
    ax.bar(x - w / 2, fmt_vals, w, yerr=fmt_err, capsize=3, color=PALETTE[0], label="Format pass % (95% CI)")
    ax.bar(x + w / 2, lint_clean, w, color=PALETTE[2], label="Harper lint-clean %")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_title("B. Format Compliance & Lint Cleanliness")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8.5)

    # (C) Grammar & Fact Preservation
    ax = axes[1, 0]
    ax.bar(x - w, [100 * s["grammar_reference_matches"] / max(1, s["grammar_cases"]) for s in series], w, color=PALETTE[0], label="JFLEG exact % (↑)")
    ax.bar(x, [100 * s["science_flagged"] / max(1, s["science_cases"]) for s in series], w, color=PALETTE[3], label="Science flagged % (↓)")
    ax.bar(x + w, [100 * s["missing_anchor_cases"] / max(1, s["anchor_cases"]) for s in series], w, color=PALETTE[1], label="Missing anchor % (↓)")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_title("C. Grammar & Fact Preservation")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8.5)

    # (D) Mean Words & 3-gram Repetition
    ax = axes[1, 1]
    b1 = ax.bar(x - w / 2, [s["mean_words"] for s in series], w, color=PALETTE[4], label="Mean words")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w / 2, [s["repetition"] for s in series], w, color=PALETTE[3], alpha=0.85, label="3-gram repetition")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean words")
    ax2.set_ylabel("3-gram repetition ratio")
    ax.set_title("D. Length Balance & Repetition")
    ax.grid(axis="y", alpha=0.2)
    ax.legend([b1, b2], ["Mean words", "3-gram repetition"], frameon=False, loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    saved = []
    for ext in ("pdf", "svg", "png"):
        out = base_dir / f"comparison_paper.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        saved.append(out.name)
    plt.show()
    print("\nSaved figures:", saved, "in", base_dir)


if __name__ == "__main__":
    compare(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/syllune")
