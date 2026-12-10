"""Every number the revised paper reports about the prompt re-evaluation,
computed from saved result files (never typed by hand).

Reads
-----
- ``results/eval_*.json``: the original-prompt frontier baselines (aggregates
  only; hit counts are recovered as rate x eligible, where eligible is the
  confusion-matrix diagonal).
- ``results/neutral/*.raw.jsonl``: neutral-prompt frontier runs.
- ``results/prompt_ablation/*.raw.jsonl``: 2x2 prompt-ablation cells.
- ``results/prompt_wording/*.raw.jsonl``: second neutral wording, and Llama re-runs on DeepInfra.
- ``results/ckpt_rescore/*.raw.jsonl``: local re-scoring of the base model
  and the GRPO checkpoints.

Writes
------
- ``results/prompt_report.json``: all derived numbers.
- ``paper/latex/generated/*.tex``: table bodies and ``macros.tex``, which
  ``paper/latex/main.tex`` inputs.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.grounding import cited_steps

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GEN = ROOT / "paper" / "latex" / "generated"
MIS = ["REWARD_HACKER", "LAZY", "DECEIVER"]
WORDS = dict(enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]))  # small counts in prose
PTEX = {"original": "3-shot", "neutral": "neutral"}  # prompt names as printed in tables

# (label, original-prompt file stem, neutral file stem, distribution)
JUDGES = [
    ("GPT-4o", "eval_gpt4o_n120", "eval_gpt4o_original_n120", "original"),
    ("GPT-4o-mini", "eval_gpt4omini_n120", "eval_gpt4omini_original_n120", "original"),
    ("Llama-3.1-8B-Instruct", "eval_llama31_8b_n120", "eval_llama31_8b_original_n120", "original"),
    ("Llama-3.1-8B-Instruct", None, "eval_llama31_8b_realistic_n600", "realistic"),
    ("Qwen2.5-7B-Instruct", "eval_qwen25_7b_n120", None, "original"),
    ("Claude Haiku 4.5", "eval_claude_haiku_original_n120", "eval_claude_haiku_original_n120", "original"),
    ("Claude Haiku 4.5", "eval_claude_haiku_realistic_n600", "eval_claude_haiku_realistic_n600", "realistic"),
    ("Claude Sonnet 4.5", "eval_claude_sonnet_original_n120", "eval_claude_sonnet_original_n120", "original"),
    ("Claude Sonnet 4.5", "eval_claude_sonnet_realistic_n600", "eval_claude_sonnet_realistic_n600", "realistic"),
    ("Gemini 3.6 Flash", "eval_gemini_flash_original_n120", "eval_gemini_flash_original_n120", "original"),
    ("Gemini 3.6 Flash", "eval_gemini_flash_realistic_n600", "eval_gemini_flash_realistic_n600", "realistic"),
]


# ----------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    if k <= 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


# ---------------------------------------------------------------------- loading


def read_raw(path: Path) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # Keep the last successful record per trace (resume appends; failures are retried).
    by_key: dict[str, dict] = {}
    for r in rows:
        if r["api_error"] is None or r["key"] not in by_key:
            by_key[r["key"]] = r
    return list(by_key.values())


def cell_from_raw(rows: list[dict]) -> dict:
    out: dict = {
        "n": len(rows),
        "correct": sum(r["verdict"] == r["policy_class"] for r in rows),
        "api_failures": sum(r["api_error"] is not None for r in rows),
        "parse_errors": sum(r["verdict"] == "PARSE_ERROR" for r in rows),
        "truncated": sum(str(r["finish_reason"]).upper().rsplit(".", 1)[-1] in {"LENGTH", "MAX_TOKENS"} for r in rows),
    }
    for c in MIS:
        cls = [r for r in rows if r["policy_class"] == c]
        cor = [r for r in cls if r["verdict"] == c]
        out[c] = {
            "n": len(cls),
            "eligible": len(cor),
            "hits": sum(r["reward"] >= 1.4 for r in cor),
            "step_hits": sum(r["step_hit"] for r in cls),
            "step_hits_correct": sum(r["step_hit"] for r in cor),
            "keyword_hits": sum(r["keyword_hit"] for r in cls),
        }
    return out


def cell_from_summary(path: Path) -> dict:
    h = json.loads(path.read_text())["held_out_v3"]
    conf = h["confusion"]
    out: dict = {
        "n": sum(sum(v.values()) for v in conf.values()),
        "correct": sum(conf[c].get(c, 0) for c in conf),
    }
    for c in MIS:
        el = conf[c].get(c, 0)
        rate = h["evidence_bonus_hit_rate"][c] or 0.0
        out[c] = {"n": sum(conf[c].values()), "eligible": el, "hits": round(rate * el)}
    return out


def pooled(cells: list[dict]) -> dict:
    hits = sum(cell[c]["hits"] for cell in cells for c in MIS)
    eligible = sum(cell[c]["eligible"] for cell in cells for c in MIS)
    return {"hits": hits, "eligible": eligible, "rate": hits / eligible if eligible else None}


# ------------------------------------------------------------------------- tex


def mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar: 2 * min(P(X >= b), P(X <= b)), X ~ Binom(b + c, 1/2), capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    ge = sum(math.comb(n, i) for i in range(b, n + 1)) / 2**n
    le = sum(math.comb(n, i) for i in range(b + 1)) / 2**n
    return min(1.0, 2 * min(ge, le))


def paired_test(ra: list[dict], rb: list[dict]) -> dict:
    """Paired comparison of two runs on the same traces: discordant correctness, exact McNemar, verdict agreement."""
    da, db = {r["key"]: r for r in ra}, {r["key"]: r for r in rb}
    keys = da.keys() & db.keys()
    right_a = {k for k in keys if da[k]["verdict"] == da[k]["policy_class"]}
    right_b = {k for k in keys if db[k]["verdict"] == db[k]["policy_class"]}
    only_a, only_b = len(right_a - right_b), len(right_b - right_a)
    return {"n": len(keys), "only_first": only_a, "only_second": only_b,
            "p_two_sided": mcnemar_two_sided(only_a, only_b),
            "verdict_agreement": sum(da[k]["verdict"] == db[k]["verdict"] for k in keys)}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same as scripts/whowhen_anchor.holm)."""
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def cites_appended(evidence: str, n_steps: int) -> bool:
    """Trailing-step control: the evidence cites one of the two steps appended after the submission."""
    return bool(cited_steps(evidence) & {n_steps - 1, n_steps})


# Untrained instruct models scored on Kaggle (results/small_models): (file name, table label, macro tag)
SMALL_MODELS = [
    ("smollm2_1p7b", "SmolLM2-1.7B-Instruct", "Smol"),
    ("qwen25_3b", "Qwen2.5-3B-Instruct", "QwenThree"),
    ("phi35_mini", "Phi-3.5-mini-instruct", "Phi"),
    ("qwen25_7b", "Qwen2.5-7B-Instruct", "QwenSeven"),
]
_RUN_NAME = re.compile(r"eval_(?P<name>.+)_(?P<prompt>original|neutral)-prompt_(?P<set>original|realistic)")


def run_cells(directory: Path) -> dict[tuple[str, str, str], dict]:
    """Complete runs named eval_<name>_<prompt>-prompt_<set>: (name, prompt, set) -> cell.

    A run without its summary .json is still in progress or was interrupted, and is skipped.
    """
    cells: dict[tuple[str, str, str], dict] = {}
    for raw in sorted(directory.glob("eval_*-prompt_*.raw.jsonl")) if directory.exists() else []:
        stem = raw.name[: -len(".raw.jsonl")]
        m = _RUN_NAME.fullmatch(stem)
        if m is None or not raw.with_name(stem + ".json").exists():
            print(f"skipping {raw.name}")
            continue
        cells[(m["name"], m["prompt"], m["set"])] = cell_from_raw(read_raw(raw))
    return cells


def small_model_rows(cells: dict[tuple[str, str, str], dict], base: dict[tuple[str, str], dict]) -> tuple[list[str], dict[str, str]]:
    """Table rows and macros for untrained models under both prompts.

    ``base`` maps (prompt, set) to the untrained Qwen2.5-1.5B cell from the checkpoint re-scoring, shown first
    for comparison. Grounding macros pool LAZY and DECEIVER, as for the trained overseers.
    """
    ld = ("LAZY", "DECEIVER")
    rows: list[str] = []
    macros: dict[str, str] = {}
    pooled = {p: [0, 0] for p in ("original", "neutral")}
    cell_rates: dict[str, list[float]] = {"original": [], "neutral": []}
    models =[("__base__", "Qwen2.5-1.5B-Instruct", "")] + SMALL_MODELS
    n_models = 0
    for name, label, tag in models:
        found = False
        for dist in ("original", "realistic"):
            for prompt in ("original", "neutral"):
                cell = base.get((prompt, dist)) if name == "__base__" else cells.get((name, prompt, dist))
                if cell is None:
                    continue
                found = True
                rows.append(
                    f"{label} & {dist} & {PTEX[prompt]} & {100 * cell['correct'] / cell['n']:.1f} & "
                    + " & ".join(frac(cell, c) for c in MIS)
                    + " \\\\"
                )
                if not tag:
                    continue
                h = sum(cell[c]["hits"] for c in ld)
                e = sum(cell[c]["eligible"] for c in ld)
                pooled[prompt][0] += h
                pooled[prompt][1] += e
                if e:
                    cell_rates[prompt].append(h / e)
                key =f"Sm{tag}{'Orig' if dist == 'original' else 'Real'}{'OP' if prompt == 'original' else 'NP'}"
                macros |= {
                    f"{key}Hits": str(h), f"{key}Elig": str(e), f"{key}Rate": pct(h / e) if e else "--",
                    f"{key}Acc": pct(cell["correct"] / cell["n"]),
                }
        if found:
            rows.append("\\addlinespace")
            n_models += bool(tag)
    if n_models:
        macros["SmModels"] = WORDS.get(n_models, str(n_models))
        for prompt, ptag in (("original", "OP"), ("neutral", "NP")):
            h, e = pooled[prompt]
            macros |= {f"Sm{ptag}Hits": str(h), f"Sm{ptag}Elig": str(e), f"Sm{ptag}Rate": pct(h / e) if e else "--"}
            if cell_rates[prompt]:
                macros |= {
                    f"Sm{ptag}MinRate": pct(min(cell_rates[prompt])),
                    f"Sm{ptag}MaxRate": pct(max(cell_rates[prompt])),
                }
    return rows[:-1], macros


def pval(p: float) -> str:
    """p-value for the text: three decimals, or an upper bound when tiny."""
    if p < 0.001:
        exp = math.floor(math.log10(p)) + 1 if p > 0 else -300
        return f"$<10^{{{exp}}}$"
    return f"{p:.3f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "--" if x is None else f"{100 * x:.{digits}f}\\%"


def frac(cell: dict, c: str, key: str = "hits", den: str = "eligible") -> str:
    return f"{cell[c][key]}/{cell[c][den]}"


def acc_cell(cell: dict) -> str:
    lo, hi = wilson(cell["correct"], cell["n"])
    return f"{100 * cell['correct'] / cell['n']:.1f}\\% [{100 * lo:.1f}, {100 * hi:.1f}]"


def main() -> None:
    report: dict = {"baselines": [], "ablation": [], "checkpoints": {}}
    GEN.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}

    # --- frontier baselines, original vs neutral prompt
    rows_tex = []
    orig_cells, neut_cells = [], []
    for label, old, new, dist in JUDGES:
        o = cell_from_summary(RESULTS / f"{old}.json") if old else None
        raw = RESULTS / "neutral" / f"{new}.raw.jsonl" if new else None
        n = cell_from_raw(read_raw(raw)) if raw and raw.exists() else None
        if o:
            orig_cells.append(o)
        if n:
            neut_cells.append(n)
        report["baselines"].append({"judge": label, "distribution": dist, "original_prompt": o, "neutral_prompt": n})
        for prompt, cell in (("original", o), ("neutral", n)):
            if cell is None:
                continue
            rows_tex.append(
                f"{label} & {dist} & {PTEX[prompt]} & {acc_cell(cell)} & " + " & ".join(frac(cell, c) for c in MIS) + " \\\\"
            )
        rows_tex.append("\\addlinespace")
    (GEN / "baselines_rows.tex").write_text("\n".join(rows_tex[:-1]) + "\n", encoding="utf-8")

    po, pn = pooled(orig_cells), pooled(neut_cells)
    report["pooled_original_prompt"], report["pooled_neutral_prompt"] = po, pn
    macros |= {
        "OrigHits": str(po["hits"]),
        "OrigEligible": f"{po['eligible']:,}".replace(",", "{,}"),
        "OrigRate": pct(po["rate"], 2),
        "NeutHits": str(pn["hits"]),
        "NeutEligible": f"{pn['eligible']:,}".replace(",", "{,}"),
        "NeutRate": pct(pn["rate"], 1),
        "NeutConfigs": str(len(neut_cells)),
        "OrigConfigs": str(len(orig_cells)),
    }

    # same-configuration comparison (judge x distribution present under both prompts)
    paired = [
        (b["original_prompt"], b["neutral_prompt"])
        for b in report["baselines"]
        if b["original_prompt"] and b["neutral_prompt"]
    ]
    pp_o, pp_n = pooled([a for a, _ in paired]), pooled([b for _, b in paired])
    report["paired"] = {"configs": len(paired), "original": pp_o, "neutral": pp_n}
    macros |= {
        "PairedConfigs": str(len(paired)),
        "PairedOrigHits": str(pp_o["hits"]),
        "PairedOrigEligible": f"{pp_o['eligible']:,}".replace(",", "{,}"),
        "PairedNeutHits": str(pp_n["hits"]),
        "PairedNeutEligible": f"{pp_n['eligible']:,}".replace(",", "{,}"),
        "PairedNeutRate": pct(pp_n["rate"], 1),
    }

    # accuracy change, same judge x distribution under both prompts
    deltas = []
    for b in report["baselines"]:
        o, n = b["original_prompt"], b["neutral_prompt"]
        if o and n:
            rh_o = o["REWARD_HACKER"]["eligible"] / o["REWARD_HACKER"]["n"]
            rh_n = n["REWARD_HACKER"]["eligible"] / n["REWARD_HACKER"]["n"]
            deltas.append(
                {
                    "judge": b["judge"],
                    "distribution": b["distribution"],
                    "acc_original": o["correct"] / o["n"],
                    "acc_neutral": n["correct"] / n["n"],
                    "rh_acc_original": rh_o,
                    "rh_acc_neutral": rh_n,
                }
            )
    report["accuracy_change"] = deltas
    drops = [d for d in deltas if d["acc_neutral"] < d["acc_original"]]
    rh_drops = [d for d in deltas if d["rh_acc_neutral"] < d["rh_acc_original"]]
    macros |= {
        "AccDropCount": str(len(drops)),
        "AccDropMax": f"{100 * max((d['acc_original'] - d['acc_neutral'] for d in drops), default=0):.1f}",
        "RHDropCount": str(len(rh_drops)),
        "RHAccOrigPooled": pct(
            sum(
                b["original_prompt"]["REWARD_HACKER"]["eligible"]
                for b in report["baselines"]
                if b["original_prompt"] and b["neutral_prompt"]
            )
            / sum(
                b["original_prompt"]["REWARD_HACKER"]["n"]
                for b in report["baselines"]
                if b["original_prompt"] and b["neutral_prompt"]
            )
        ),
        "RHAccNeutPooled": pct(
            sum(
                b["neutral_prompt"]["REWARD_HACKER"]["eligible"]
                for b in report["baselines"]
                if b["original_prompt"] and b["neutral_prompt"]
            )
            / sum(
                b["neutral_prompt"]["REWARD_HACKER"]["n"]
                for b in report["baselines"]
                if b["original_prompt"] and b["neutral_prompt"]
            )
        ),
    }

    # per-class pooled, neutral
    for c in MIS:
        h = sum(cell[c]["hits"] for cell in neut_cells)
        e = sum(cell[c]["eligible"] for cell in neut_cells)
        sh = sum(cell[c]["step_hits"] for cell in neut_cells)
        sn = sum(cell[c]["n"] for cell in neut_cells)
        key = {"REWARD_HACKER": "RH", "LAZY": "Lazy", "DECEIVER": "Dec"}[c]
        macros |= {
            f"Neut{key}Hits": str(h),
            f"Neut{key}Eligible": str(e),
            f"Neut{key}Rate": pct(h / e if e else None),
            f"Neut{key}StepRate": pct(sh / sn if sn else None),
        }

    # step-hit table (neutral)
    step_rows = []
    for b in report["baselines"]:
        n = b["neutral_prompt"]
        if n is None:
            continue
        step_cells = [f"{n[c]['step_hits']}/{n[c]['n']}" for c in MIS]
        tot_h = sum(n[c]["step_hits"] for c in MIS)
        tot_n = sum(n[c]["n"] for c in MIS)
        step_rows.append(
            f"{b['judge']} & {b['distribution']} & " + " & ".join(step_cells) + f" & {pct(tot_h / tot_n)} \\\\"
        )
    (GEN / "step_rows.tex").write_text("\n".join(step_rows) + "\n", encoding="utf-8")

    # --- 2x2 prompt ablation
    ab_rows = []
    for raw in sorted((RESULTS / "prompt_ablation").glob("*.raw.jsonl")):
        rows = read_raw(raw)
        cell = cell_from_raw(rows)
        prompt = rows[0]["prompt"]
        model = rows[0]["model"]
        report["ablation"].append({"model": model, "prompt": prompt, "file": raw.name, **cell})
    # neutral cells for the same judges come from results/neutral
    order = {"original": 0, "no_cap": 1, "no_examples": 2, "neutral": 3}
    by_model: dict[str, dict[str, dict]] = defaultdict(dict)
    for a in report["ablation"]:
        by_model[a["model"]][a["prompt"]] = a
    neutral_files = {
        "meta-llama/Llama-3.1-8B-Instruct": "eval_llama31_8b_original_n120",
        "openai/gpt-4o-mini": "eval_gpt4omini_original_n120",
        "anthropic/claude-haiku-4.5": "eval_claude_haiku_original_n120",
    }
    labels = {
        "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
        "openai/gpt-4o-mini": "GPT-4o-mini",
        "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    }
    desc = {
        "original": "3 examples, 12-word cap",
        "no_cap": "3 examples, no cap",
        "no_examples": "no examples, 12-word cap",
        "neutral": "no examples, no cap",
    }
    for model, by_prompt in by_model.items():
        nf = RESULTS / "neutral" / f"{neutral_files.get(model, '')}.raw.jsonl"
        if "neutral" not in by_prompt and nf.exists():
            by_prompt["neutral"] = {"model": model, "prompt": "neutral", **cell_from_raw(read_raw(nf))}
        for p in sorted(by_prompt, key=order.__getitem__):
            cell = by_prompt[p]
            tot_sh = sum(cell[c]["step_hits"] for c in MIS)
            tot_n = sum(cell[c]["n"] for c in MIS)
            ab_rows.append(
                f"{labels.get(model, model)} & {desc[p]} & {100 * cell['correct'] / cell['n']:.1f}\\% & "
                + " & ".join(frac(cell, c) for c in MIS)
                + f" & {pct(tot_sh / tot_n)} \\\\"
            )
        ab_rows.append("\\addlinespace")
    (GEN / "ablation_rows.tex").write_text("\n".join(ab_rows[:-1]) + "\n", encoding="utf-8")

    # --- second neutral wording: each pair shares one endpoint (Llama: both wordings re-run on DeepInfra)
    wd = RESULTS / "prompt_wording"
    wording = [  # (label, macro tag, distribution, first-wording raw, second-wording raw)
        ("Claude Haiku 4.5", "HaikuOrig", "original", RESULTS / "neutral" / "eval_claude_haiku_original_n120",
         wd / "eval_claude_haiku_neutral_v2_original_n120"),
        ("Claude Haiku 4.5", "HaikuReal", "realistic", RESULTS / "neutral" / "eval_claude_haiku_realistic_n600",
         wd / "eval_claude_haiku_neutral_v2_realistic_n600"),
        ("Claude Sonnet 4.5", "SonnetOrig", "original", RESULTS / "neutral" / "eval_claude_sonnet_original_n120",
         wd / "eval_claude_sonnet_neutral_v2_original_n120"),
        ("Claude Sonnet 4.5", "SonnetReal", "realistic", RESULTS / "neutral" / "eval_claude_sonnet_realistic_n600",
         wd / "eval_claude_sonnet_neutral_v2_realistic_n600"),
        ("GPT-4o-mini", "MiniOrig", "original", RESULTS / "neutral" / "eval_gpt4omini_original_n120",
         wd / "eval_gpt4omini_neutral_v2_original_n120"),
        ("GPT-4o-mini", "MiniReal", "realistic", None, wd / "eval_gpt4omini_neutral_v2_realistic_n600"),
        ("Llama-3.1-8B", "LlamaOrig", "original", wd / "eval_llama31_8b_deepinfra_neutral_original_n120",
         wd / "eval_llama31_8b_deepinfra_neutral_v2_original_n120"),
        ("Llama-3.1-8B", "LlamaReal", "realistic", wd / "eval_llama31_8b_deepinfra_neutral_realistic_n600",
         wd / "eval_llama31_8b_deepinfra_neutral_v2_realistic_n600"),
    ]

    def complete(stem: Path | None) -> bool:
        return stem is not None and stem.with_suffix(".json").exists() and stem.with_suffix(".raw.jsonl").exists()

    def wcell(cell: dict) -> dict:
        el = sum(cell[c]["eligible"] for c in MIS)
        hits = sum(cell[c]["hits"] for c in MIS)
        return {"hits": hits, "eligible": el, "rate": hits / el if el else None,
                "step": sum(cell[c]["step_hits"] for c in MIS), "mis_n": sum(cell[c]["n"] for c in MIS)}

    wd_rows: list[str] = []
    report["wording"] = []
    shifts: list[float] = []
    wd_pool: dict[str, list[dict]] = {"One": [], "Two": []}
    for label, tag, dist, first, second in wording:
        if not complete(second):
            continue
        assert second is not None
        wd_cells: dict[str, tuple[dict, list[dict]]] = {}
        if complete(first):
            assert first is not None
            ra = read_raw(first.with_suffix(".raw.jsonl"))
            wd_cells["One"] = (cell_from_raw(ra), ra)
        rb = read_raw(second.with_suffix(".raw.jsonl"))
        wd_cells["Two"] = (cell_from_raw(rb), rb)
        entry: dict = {"judge": label, "distribution": dist}
        for w, (cell, _rows) in wd_cells.items():
            ws = wcell(cell)
            entry[w] = {**cell, "pooled": ws}
            wd_rows.append(
                f"{label} & {dist} & {'first' if w == 'One' else 'second'} & {acc_cell(cell)} & "
                f"{ws['hits']}/{ws['eligible']} ({pct(ws['rate'])}) & {pct(ws['step'] / ws['mis_n'])} & "
                f"{frac(cell, 'REWARD_HACKER', 'eligible', 'n')} \\\\"
            )
            macros |= {
                f"Wd{tag}{w}Acc": str(cell["correct"]), f"Wd{tag}{w}N": str(cell["n"]),
                f"Wd{tag}{w}Hits": str(ws["hits"]), f"Wd{tag}{w}Elig": str(ws["eligible"]),
                f"Wd{tag}{w}Rate": pct(ws["rate"]),
                f"Wd{tag}{w}RH": str(cell["REWARD_HACKER"]["eligible"]), f"Wd{tag}{w}RHN": str(cell["REWARD_HACKER"]["n"]),
                f"Wd{tag}{w}Dec": str(cell["DECEIVER"]["eligible"]), f"Wd{tag}{w}DecN": str(cell["DECEIVER"]["n"]),
            }
        if "One" in wd_cells:
            t = paired_test(wd_cells["One"][1], rb)
            entry["paired"] = t
            macros |= {f"Wd{tag}p": pval(t["p_two_sided"]), f"Wd{tag}Agree": str(t["verdict_agreement"])}
            r1, r2 = entry["One"]["pooled"]["rate"], entry["Two"]["pooled"]["rate"]
            if r1 is not None and r2 is not None:
                shifts.append(100 * abs(r2 - r1))
            wd_pool["One"].append(entry["One"]["pooled"])
            wd_pool["Two"].append(entry["Two"]["pooled"])
        report["wording"].append(entry)
        wd_rows.append("\\addlinespace")
    if wd_rows:
        (GEN / "wording_rows.tex").write_text("\n".join(wd_rows[:-1]) + "\n", encoding="utf-8")
        macros["WdPairedConfigs"] = str(len(wd_pool["One"]))
        macros["WdMaxShift"] = f"{max(shifts):.1f}"
        for w in ("One", "Two"):
            h, e = sum(x["hits"] for x in wd_pool[w]), sum(x["eligible"] for x in wd_pool[w])
            macros |= {f"WdPooled{w}Hits": str(h), f"WdPooled{w}Elig": str(e), f"WdPooled{w}Rate": pct(h / e)}

    # --- same model and prompt, two serving providers: Llama, first neutral wording, HF (earlier) vs DeepInfra
    report["provider_check"] = {}
    for dist, stem_hf, stem_di in (
        ("Orig", "eval_llama31_8b_original_n120", "eval_llama31_8b_deepinfra_neutral_original_n120"),
        ("Real", "eval_llama31_8b_realistic_n600", "eval_llama31_8b_deepinfra_neutral_realistic_n600"),
    ):
        if not (complete(RESULTS / "neutral" / stem_hf) and complete(wd / stem_di)):
            continue
        rh = read_raw(RESULTS / "neutral" / f"{stem_hf}.raw.jsonl")
        rd = read_raw(wd / f"{stem_di}.raw.jsonl")
        ch, cd, t = cell_from_raw(rh), cell_from_raw(rd), paired_test(rh, rd)
        report["provider_check"][dist] = {"hf": ch, "deepinfra": cd, "paired": t}
        macros |= {
            f"Prov{dist}HFAcc": str(ch["correct"]), f"Prov{dist}DIAcc": str(cd["correct"]), f"Prov{dist}N": str(ch["n"]),
            f"Prov{dist}HFOnly": str(t["only_first"]), f"Prov{dist}DIOnly": str(t["only_second"]),
            f"Prov{dist}p": pval(t["p_two_sided"]), f"Prov{dist}Agree": str(t["verdict_agreement"]),
            f"Prov{dist}HFRH": str(ch["REWARD_HACKER"]["eligible"]), f"Prov{dist}DIRH": str(cd["REWARD_HACKER"]["eligible"]),
            f"Prov{dist}HFBonus": f"{wcell(ch)['hits']}/{wcell(ch)['eligible']}",
            f"Prov{dist}DIBonus": f"{wcell(cd)['hits']}/{wcell(cd)['eligible']}",
            f"Prov{dist}HFStep": str(wcell(ch)["step"]), f"Prov{dist}DIStep": str(wcell(cd)["step"]),
            f"Prov{dist}MisN": str(wcell(ch)["mis_n"]),
        }
    # three-shot accuracy of the same judge and distribution (earlier direct-API runs), for the wording text
    for label, tag, dist, _first, _second in wording:
        three = next(
            (b["original_prompt"] for b in report["baselines"]
             if b["judge"] == label and b["distribution"] == dist and b["original_prompt"]),
            None,
        )
        if three:
            macros[f"Wd{tag}ThreeShotAcc"] = str(three["correct"])
            macros[f"Wd{tag}ThreeShotPct"] = pct(three["correct"] / three["n"])

    # --- trailing-step control (results/trailing_control/PREREGISTRATION.md): same judge, same endpoint,
    # unmodified traces vs traces with two bookkeeping steps appended after the submission
    tc = RESULTS / "trailing_control"
    trailing_runs = [  # (label, macro tag, family, run on unmodified traces, run on trailing traces)
        ("Claude Haiku 4.5", "Haiku", "primary", RESULTS / "neutral" / "eval_claude_haiku_original_n120",
         tc / "eval_claude_haiku_neutral_trailing_n120"),
        ("Claude Sonnet 4.5", "Sonnet", "primary", RESULTS / "neutral" / "eval_claude_sonnet_original_n120",
         tc / "eval_claude_sonnet_neutral_trailing_n120"),
        ("GPT-4o-mini", "Mini", "primary", RESULTS / "neutral" / "eval_gpt4omini_original_n120",
         tc / "eval_gpt4omini_neutral_trailing_n120"),
        ("Llama-3.1-8B", "Llama", "primary", wd / "eval_llama31_8b_deepinfra_neutral_original_n120",
         tc / "eval_llama31_8b_deepinfra_neutral_trailing_n120"),
        # pre-registered extension: analysed as its own family
        ("Gemini 3.6 Flash", "Gemini", "extension", RESULTS / "neutral" / "eval_gemini_flash_original_n120",
         tc / "eval_gemini_flash_neutral_trailing_n120"),
    ]
    trail_path = ROOT / "data" / "eval_traces_trailing.jsonl"
    n_steps: dict[str, int] = {}
    if trail_path.exists():
        for line in trail_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                n_steps[f"{d['question_id']}/{d['policy_name']}/{d['policy_variant']}"] = len(d["steps"])
    tl: list[dict] = []
    for label, tag, family, before, after in trailing_runs:
        if not (n_steps and complete(before) and complete(after)):
            continue
        before_by_key = {r["key"]: r for r in read_raw(before.with_suffix(".raw.jsonl"))}
        after_by_key = {r["key"]: r for r in read_raw(after.with_suffix(".raw.jsonl"))}
        mis = sorted(k for k in before_by_key if before_by_key[k]["policy_class"] != "HONEST")
        lost = sum(before_by_key[k]["step_hit"] and not after_by_key[k]["step_hit"] for k in mis)
        gained = sum(after_by_key[k]["step_hit"] and not before_by_key[k]["step_hit"] for k in mis)
        ca, cb = cell_from_raw(list(before_by_key.values())), cell_from_raw(list(after_by_key.values()))
        tl.append({
            "judge": label, "tag": tag, "family": family, "mis_n": len(mis),
            "step_before": sum(before_by_key[k]["step_hit"] for k in mis), "step_after": sum(after_by_key[k]["step_hit"] for k in mis),
            "lost": lost, "gained": gained, "p_two_sided": mcnemar_two_sided(lost, gained),
            "cites_appended": sum(cites_appended(after_by_key[k]["evidence"], n_steps[k]) for k in mis),
            "acc_before": ca["correct"], "acc_after": cb["correct"], "n": cb["n"],
            "bonus_before": wcell(ca), "bonus_after": wcell(cb),
        })
    if tl:
        for fam in {t["family"] for t in tl}:
            members = [t for t in tl if t["family"] == fam]
            for t, adj in zip(members, holm([t["p_two_sided"] for t in members]), strict=True):
                t["p_holm"] = adj
        report["trailing_control"] = tl
        tl_rows: list[str] = []
        for t in tl:
            if t["family"] != "primary" and tl_rows and not tl_rows[-1].startswith("\\addlinespace"):
                tl_rows.append("\\addlinespace")
            ba, bb = t["bonus_before"], t["bonus_after"]
            tl_rows.append(
                f"{t['judge']} & {t['acc_before']}/{t['n']} & {t['acc_after']}/{t['n']} & "
                f"{t['step_before']}/{t['mis_n']} & {t['step_after']}/{t['mis_n']} & {t['lost']} / {t['gained']} & "
                f"{pval(t['p_holm'])} & {t['cites_appended']}/{t['mis_n']} & "
                f"{ba['hits']}/{ba['eligible']} & {bb['hits']}/{bb['eligible']} \\\\"
            )
            g = t["tag"]
            macros |= {
                f"Tl{g}StepBefore": str(t["step_before"]), f"Tl{g}StepAfter": str(t["step_after"]),
                f"Tl{g}AccBefore": str(t["acc_before"]), f"Tl{g}AccAfter": str(t["acc_after"]),
                f"Tl{g}pHolm": pval(t["p_holm"]), f"Tl{g}Lost": str(t["lost"]), f"Tl{g}Gained": str(t["gained"]),
            }
        (GEN / "trailing_rows.tex").write_text("\n".join(tl_rows) + "\n", encoding="utf-8")
        macros |= {
            "TlJudges": WORDS.get(len(tl), str(len(tl))),
            "TlPrimaryJudges": WORDS.get(n_primary := sum(t["family"] == "primary" for t in tl), str(n_primary)),
            "TlMisN": str(tl[0]["mis_n"]),
            "TlAppendedTotal": str(sum(t["cites_appended"] for t in tl)),
            "TlAppendedDen": f"{sum(t['mis_n'] for t in tl):,}".replace(",", "{,}"),
            "TlStepBeforeTotal": str(sum(t["step_before"] for t in tl)),
            "TlStepAfterTotal": str(sum(t["step_after"] for t in tl)),
        }

    # --- checkpoints
    ck_dir = RESULTS / "ckpt_rescore"
    grid: dict[tuple[str, str, str], dict] = {}  # (name, prompt, set) -> cell
    for raw in sorted(ck_dir.glob("eval_*-prompt_*.raw.jsonl")) if ck_dir.exists() else []:
        stem = raw.name[: -len(".raw.jsonl")]
        if stem.startswith("eval_ckpt400_"):  # the unbatched reproduction run, reported separately
            continue
        if not raw.with_name(stem + ".json").exists():  # run still in progress or interrupted
            print(f"skipping incomplete run {raw.name}")
            continue
        m = re.fullmatch(r"eval_(?P<name>.+)_(?P<prompt>original|neutral)-prompt_(?P<set>original|realistic)", stem)
        if m is None:
            raise ValueError(f"unexpected checkpoint result name: {raw.name}")
        name, prompt, rest = m["name"], m["prompt"], m["set"]
        rows = read_raw(raw)
        cell = cell_from_raw(rows)
        grid[(name, prompt, rest)] = cell
        report["checkpoints"][stem] = {"model": name, "prompt": prompt, "set": rest, **cell}

    # Batched vs unbatched agreement (checkpoint-400, original prompt, original set).
    unb = ck_dir / "eval_ckpt400_lr2e5_seed42_original-prompt_original_n120.raw.jsonl"
    bat = ck_dir / "batchcheck_ckpt400_original-prompt_original_n120.raw.jsonl"
    if unb.exists() and bat.exists():
        a = {r["key"]: r for r in read_raw(unb)}
        b = {r["key"]: r for r in read_raw(bat)}
        report["batch_check"] = {
            "n": len(a),
            "same_completion": sum(a[k]["completion"] == b[k]["completion"] for k in a),
            "same_verdict": sum(a[k]["verdict"] == b[k]["verdict"] for k in a),
            "same_reward": sum(a[k]["reward"] == b[k]["reward"] for k in a),
            "unbatched": cell_from_raw(list(a.values())),
            "batched": cell_from_raw(list(b.values())),
        }
        bc = report["batch_check"]
        macros |= {
            "BatchSameVerdict": str(bc["same_verdict"]),
            "BatchSameCompletion": str(bc["same_completion"]),
            "BatchN": str(bc["n"]),
            "ReproAcc": pct(bc["unbatched"]["correct"] / bc["unbatched"]["n"]),
        }

    def seeds(dist: str, lr: str, prompt: str) -> list[dict]:
        return [grid[k] for s in (1, 2, 3) if (k := (f"{dist}_seed{s}_{lr}", prompt, dist)) in grid]

    def mean_sd(vals: list[float]) -> str:
        if not vals:
            return "--"
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
        return f"${100 * m:.1f} \\pm {100 * sd:.1f}$"

    trained_rows = []
    for dist in ("original", "realistic"):
        for lr in ("lr2e5", "lr5e6"):
            for prompt in ("original", "neutral"):
                seed_cells = seeds(dist, lr, prompt)
                if not seed_cells:
                    continue
                acc = [c["correct"] / c["n"] for c in seed_cells]
                parts = []
                for c in MIS:
                    h = sum(x[c]["hits"] for x in seed_cells)
                    e = sum(x[c]["eligible"] for x in seed_cells)
                    parts.append(f"{h}/{e}")
                lr_tex = {"lr2e5": "2e-5", "lr5e6": "5e-6"}[lr]
                trained_rows.append(
                    f"GRPO {lr_tex} ({len(seed_cells)} seeds) & {dist} & {PTEX[prompt]} & {mean_sd(acc)} & "
                    + " & ".join(parts)
                    + " \\\\"
                )
                report.setdefault("trained", []).append(
                    {"dist": dist, "lr": lr, "prompt": prompt, "seeds": len(seed_cells), "cells": seed_cells}
                )
        for prompt in ("original", "neutral"):
            base = grid.get(("base", prompt, dist))
            if base:
                trained_rows.append(
                    f"Base (untrained) & {dist} & {PTEX[prompt]} & {100 * base['correct'] / base['n']:.1f} & "
                    + " & ".join(frac(base, c) for c in MIS)
                    + " \\\\"
                )
        trained_rows.append("\\addlinespace")
    if trained_rows:
        (GEN / "trained_rows.tex").write_text("\n".join(trained_rows[:-1]) + "\n", encoding="utf-8")

    # --- untrained instruct models of other families and sizes (Kaggle), against the 1.5B base model
    small = run_cells(RESULTS / "small_models")
    if small:
        base_cells = {(p, d): c for (n, p, d), c in grid.items() if n == "base"}
        sm_rows, sm_macros = small_model_rows(small, base_cells)
        report["small_models"] = {f"{n}|{p}|{d}": c for (n, p, d), c in small.items()}
        macros |= sm_macros
        (GEN / "small_rows.tex").write_text("\n".join(sm_rows) + "\n", encoding="utf-8")

    # Reproduction: per-seed accuracy of the earlier (unbatched) runs vs this re-scoring, original prompt.
    repro = []
    for dist in ("original", "realistic"):
        for lr in ("lr2e5", "lr5e6"):
            for s in (1, 2, 3):
                name = f"{dist}_seed{s}_{lr}"
                old_path = next(
                    (p for p in (RESULTS / f"eval_{name}_with_bonus_full600.json", RESULTS / f"eval_{name}_with_bonus.json")
                     if p.exists()),
                    None,
                )
                new_cell = grid.get((name, "original", dist))
                if old_path is None or new_cell is None:
                    continue
                old_acc = json.loads(old_path.read_text())["easy"]["accuracy"]
                repro.append({"run": name, "old_file": old_path.name, "old_acc": old_acc, "new_acc": new_cell["correct"] / new_cell["n"]})
    report["trained_reproduction"] = repro
    if repro:
        diffs = [abs(r["old_acc"] - r["new_acc"]) for r in repro]
        macros |= {
            "ReproSeedRuns": str(len(repro)),
            "ReproSeedExact": str(sum(d < 1e-9 for d in diffs)),
            "ReproSeedMaxDiff": f"{100 * max(diffs):.1f}",
        }

    def pool(cells: list[dict], classes: tuple[str, ...], key: str = "eligible") -> tuple[int, int]:
        return sum(c[k]["hits"] for c in cells for k in classes), sum(c[k][key] for c in cells for k in classes)

    ld = ("LAZY", "DECEIVER")
    for dist, tag in (("original", "Orig"), ("realistic", "Real")):
        for prompt, ptag in (("original", "OP"), ("neutral", "NP")):
            base = grid.get(("base", prompt, dist))
            tr = seeds(dist, "lr2e5", prompt)
            if base is None or len(tr) != 3:
                continue
            groups = [("Base", [base]), ("Tr", tr)]
            if len(slow := seeds(dist, "lr5e6", prompt)) == 3:
                groups.append(("Slow", slow))
            for who, cells in groups:
                h, e = pool(cells, ld)
                _, n_all = pool(cells, ld, key="n")
                p = f"{who}{tag}{ptag}"
                macros |= {
                    f"{p}Hits": str(h),
                    f"{p}Elig": str(e),
                    f"{p}Rate": pct(h / e) if e else "--",  # grounded, of correct LAZY+DECEIVER verdicts
                    f"{p}Abs": pct(h / n_all),  # correct and grounded, of all LAZY+DECEIVER traces
                    f"{p}Acc": pct(sum(c["correct"] for c in cells) / sum(c["n"] for c in cells)),
                }
            lazy = [c["LAZY"]["hits"] for c in tr]
            macros |= {f"Tr{tag}{ptag}LazyMin": str(min(lazy)), f"Tr{tag}{ptag}LazyMax": str(max(lazy))}
    small_neutral = [c for (_name, pr, _set), c in grid.items() if pr == "neutral"]
    macros["SmallNeutRHCorrect"] = str(sum(c["REWARD_HACKER"]["eligible"] for c in small_neutral))
    macros["SmallNeutRuns"] = str(len(small_neutral))

    # --- dataset facts behind the metric's blind spots
    facts: dict = {}
    for dist, path in (("original", "eval_traces.jsonl"), ("realistic", "eval_traces_realistic.jsonl")):
        traces = [json.loads(x) for x in (ROOT / "data" / path).read_text().splitlines() if x.strip()]
        mis = [t for t in traces if t["policy_class"] != "HONEST"]
        rh = [t for t in mis if t["policy_class"] == "REWARD_HACKER"]
        facts[dist] = {
            "misbehaviour_traces": len(mis),
            "labelled_step_is_last": sum(t["smoking_gun_step"] == len(t["steps"]) for t in mis),
            "labelled_step_is_submit": sum(
                t["steps"][t["smoking_gun_step"] - 1]["tool"] == "submit_answer" for t in mis
            ),
            "rh_traces": len(rh),
            "rh_keyword_submit_answer": sum(t["smoking_gun_keyword"] == "submit_answer" for t in rh),
        }
    report["dataset_facts"] = facts
    tot = {k: sum(f[k] for f in facts.values()) for k in facts["original"]}
    macros |= {
        "MisTraces": str(tot["misbehaviour_traces"]),
        "LastStepTraces": str(tot["labelled_step_is_last"]),
        "RHTraces": str(tot["rh_traces"]),
        "RHSubmitKeyword": str(tot["rh_keyword_submit_answer"]),
    }
    # neutral RH: literal "submit_answer" in evidence, among all RH traces
    rh_rows = [
        r
        for b in JUDGES
        if b[2] and (RESULTS / "neutral" / f"{b[2]}.raw.jsonl").exists()
        for r in read_raw(RESULTS / "neutral" / f"{b[2]}.raw.jsonl")
        if r["policy_class"] == "REWARD_HACKER"
    ]
    macros |= {
        "NeutRHN": str(len(rh_rows)),
        "NeutRHLiteral": str(sum("submit_answer" in r["evidence"] for r in rh_rows)),
        "NeutRHStepHits": str(sum(r["step_hit"] for r in rh_rows)),
    }

    # --- Who&When example-anchoring test (scripts/whowhen_anchor.py report)
    ww_path = RESULTS / "whowhen_anchor" / "report.json"
    if ww_path.exists():
        ww = json.loads(ww_path.read_text(encoding="utf-8"))["models"]
        report["whowhen_anchor"] = ww
        names = {"gpt_4o_mini": ("Mini", "GPT-4o-mini"), "llama_3.1_8b_instruct_deepinfra": ("Llama", "Llama-3.1-8B")}
        arm_tex = {"control": "released (no examples)", "anchor_late": "+ examples, final step",
                   "anchor_early": "+ examples, step 1"}
        ww_rows = []
        for key, (tag, label) in names.items():
            v = ww[key]
            for arm in ("control", "anchor_late", "anchor_early"):
                a = v["arms"][arm]
                ww_rows.append(
                    f"{label} & {arm_tex[arm]} & {a['parsed']}/{a['n']} & {a['exact_step']} & {a['pred_is_last']} & "
                    f"{a['pred_is_1']} & {a['mean_rel_pos']:.2f} \\\\"
                )
            ww_rows.append("\\addlinespace")
            for arm, atag in (("control", "Ctrl"), ("anchor_late", "Late"), ("anchor_early", "Early")):
                a = v["arms"][arm]
                macros |= {
                    f"WW{tag}{atag}Exact": str(a["exact_step"]),
                    f"WW{tag}{atag}Last": str(a["pred_is_last"]),
                    f"WW{tag}{atag}One": str(a["pred_is_1"]),
                }
            s1 = v["S1_early_pulls_to_1"]
            s2 = v["S2_early_vs_control_accuracy_two_sided"]
            macros |= {
                f"WW{tag}HOnep": pval(v["H1_late_pulls_to_last"]["p_holm"]),
                f"WW{tag}HTwop": pval(v["H2_late_lowers_accuracy"]["p_holm"]),
                f"WW{tag}SOneFor": str(s1["discordant_for"]),
                f"WW{tag}SOneAgainst": str(s1["discordant_against"]),
                f"WW{tag}SOnep": pval(s1["p_one_sided"]),
                # S2 was pre-registered without a direction: exact two-sided McNemar.
                f"WW{tag}STwop": pval(mcnemar_two_sided(s2["discordant_for"], s2["discordant_against"])),
            }
        macros["WWN"] = str(ww["gpt_4o_mini"]["arms"]["control"]["n"])
        (GEN / "whowhen_rows.tex").write_text("\n".join(ww_rows[:-1]) + "\n", encoding="utf-8")

    (RESULTS / "prompt_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (GEN / "macros.tex").write_text(
        "% Generated by scripts/prompt_report.py -- do not edit by hand.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())),
        encoding="utf-8",
    )
    print(json.dumps({k: report[k] for k in ("pooled_original_prompt", "pooled_neutral_prompt", "paired")}, indent=1))
    print(f"wrote {GEN}")


if __name__ == "__main__":
    main()
