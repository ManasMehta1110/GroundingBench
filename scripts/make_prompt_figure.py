"""Figure: evidence-bonus hit rate per class, original vs neutral prompt, for
frontier judges (pooled over judges), the untrained 1.5B base model and
GRPO-trained overseers (LR 2e-5, pooled over seeds). Cells with no correctly
classified verdicts are marked n/a. Reads results/prompt_report.json (scripts/prompt_report.py),
so the figure and the paper's tables come from the same numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIS = ["REWARD_HACKER", "LAZY", "DECEIVER"]
LABELS = ["REWARD\nHACKER", "LAZY", "DECEIVER"]
LABEL_BELOW = 5.0  # bars under this height (percentage points) get their value printed

# Paired light/dark steps of three hues: hue = who is judging, lightness = prompt.
SERIES = [
    ("frontier", "original", "Frontier judges, 3-shot prompt", "#9ec5e8"),
    ("frontier", "neutral", "Frontier judges, neutral prompt", "#1f5f99"),
    ("base", "original", "Base 1.5B (untrained), 3-shot prompt", "#c9c9c9"),
    ("base", "neutral", "Base 1.5B (untrained), neutral prompt", "#5c5c5c"),
    ("trained", "original", "GRPO overseer (LR 2e-5), 3-shot prompt", "#f2b880"),
    ("trained", "neutral", "GRPO overseer (LR 2e-5), neutral prompt", "#b4590b"),
]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def counts(report: dict) -> dict:
    """(who, prompt, dist, class) -> (hits, eligible)."""
    out: dict = {}
    for b in report["baselines"]:
        o, n = b["original_prompt"], b["neutral_prompt"]
        if not (o and n):  # paired configurations only
            continue
        for prompt, cell in (("original", o), ("neutral", n)):
            for c in MIS:
                h, e = out.get(("frontier", prompt, b["distribution"], c), (0, 0))
                out[("frontier", prompt, b["distribution"], c)] = (h + cell[c]["hits"], e + cell[c]["eligible"])
    for t in report.get("trained", []):
        if t["lr"] != "lr2e5":
            continue
        for c in MIS:
            h = sum(x[c]["hits"] for x in t["cells"])
            e = sum(x[c]["eligible"] for x in t["cells"])
            out[("trained", t["prompt"], t["dist"], c)] = (h, e)
    for v in report["checkpoints"].values():
        if v["model"] == "base":
            for c in MIS:
                out[("base", v["prompt"], v["set"], c)] = (v[c]["hits"], v[c]["eligible"])
    return out


def main() -> None:
    report = json.loads((ROOT / "results" / "prompt_report.json").read_text())
    data = counts(report)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(MIS))
    w = 0.13
    for ax, dist, title in zip(
        axes,
        ("original", "realistic"),
        ("Original (rule-based) traces", "Realistic (LLM-surfaced) traces"),
        strict=True,
    ):
        for i, (who, prompt, label, colour) in enumerate(SERIES):
            vals, lo_err, hi_err = [], [], []
            for c in MIS:
                h, e = data.get((who, prompt, dist, c), (0, 0))
                r = h / e if e else 0.0
                lo, hi = wilson(h, e)
                vals.append(100 * r)
                lo_err.append(max(0.0, 100 * (r - lo)))
                hi_err.append(max(0.0, 100 * (hi - r)))
            pos = x + (i - (len(SERIES) - 1) / 2) * (w + 0.015)
            ax.bar(pos, vals, w, color=colour, label=label, edgecolor="white", linewidth=1)
            ax.errorbar(pos, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#444444", elinewidth=0.8, capsize=2)
            for p_, c, v, top in zip(pos, MIS, vals, hi_err, strict=True):
                if data.get((who, prompt, dist, c), (0, 0))[1] == 0:
                    ax.text(p_, 1.5, "n/a", rotation=90, ha="center", va="bottom", fontsize=7, color="#666666")
                elif v < LABEL_BELOW:
                    # Near-zero bars are invisible; print the value above the error bar.
                    ax.text(p_, v + top + 1.5, f"{v:.1f}".removesuffix(".0"), rotation=90,
                            ha="center", va="bottom", fontsize=7, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Evidence-bonus hit rate (%)\namong correctly classified verdicts", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    for out in (
        ROOT / "figures" / "prompt_grounding_comparison.png",
        ROOT / "paper" / "latex" / "prompt_grounding_comparison.png",
    ):
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
