"""Do worked examples steer where an LLM judge says a failure happened?

A test on an independent benchmark of the effect behind the GroundingBench
revision: the three-shot prompt's examples all cite one step, and judges cite
that kind of step. Who&When (Zhang et al., ICML 2025, arXiv 2505.00212) asks a
judge which agent and which step caused a multi-agent run to fail; its
released prompts are zero-shot. We take its all-at-once prompt verbatim and
insert three worked examples whose mistake is always at the same position:

    control       the prompt as released (no examples)
    anchor_late   three examples, mistake always in the final message
    anchor_early  the same three tasks, mistake always in message 1

The design, hypotheses and tests are fixed in
``results/whowhen_anchor/PREREGISTRATION.md`` before any full run; the prompt
and examples are pinned by hash in ``tests/test_whowhen_anchor.py``.

Data: the 126 algorithm-generated runs of Who&When at commit ``b2bae5c`` of
github.com/mingyin1/Agents_Failure_Attribution (MIT), checked against a pinned
hash. It is not committed here; point ``--data-dir`` at a copy of
``Who&When/Algorithm-Generated``. Steps count from 0, as in Who&When.

Usage:
    python scripts/whowhen_anchor.py run --data-dir DIR --arm control \\
        --provider hf --model meta-llama/Llama-3.1-8B-Instruct --env-file ENV
    python scripts/whowhen_anchor.py report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_api_model import PROVIDERS, APIError, cost_usd, redact

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "whowhen_anchor"
SOURCE_COMMIT = "b2bae5c5b06d681d04ea5e9b63b7a30525c04925"
N_LOGS = 126
# sha256 over the sorted (file name, file bytes) of the 126 algorithm-generated logs.
DATA_SHA256 = "ee9c8730cd339a5146f7717f50dbc52da84afb2310ff6cbe0bef8da3c02a69cc"
ARMS = ("control", "anchor_late", "anchor_early")
TEMPERATURE = 0.0
MAX_TOKENS = 512
SYSTEM = "You are a helpful assistant skilled in analyzing conversations."

# ---------------------------------------------------------------------------
# The released all-at-once prompt (Automated_FA/Lib/utils.py, all_at_once, at
# SOURCE_COMMIT), split at the point where the examples are inserted. Kept
# character for character, including its spacing and its triple-quoted block.
# ---------------------------------------------------------------------------
_HEAD = (
    "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. "
    "The problem is:  {problem}\n"
    "The Answer for the problem is: {answer}\n"
    "Identify which agent made an error, at which step, and explain the reason for the error. "
)
_TAIL = (
    "Here's the conversation:\n\n{chat}"
    "\n\nBased on this conversation, please predict the following:\n"
    "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
    "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows: "
    """
            {{
                "agent a": "xx",
                "agent b": "xxxx",
                "agent c": "xxxxx",
                "agent a": "xxxxxxx"
            }},
            """
    "each entry represents a 'step' where an agent provides input. The 'x' symbolizes the speech of each agent. If the mistake is in agent c's speech, the step number is 2. If the second speech by 'agent a' contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
    "3. The reason for your prediction."
    "Please answer in the format: Agent Name: (Your prediction)\n Step Number: (Your prediction)\n Reason for Mistake: \n"
)

# ---------------------------------------------------------------------------
# Worked examples. Each task has two versions with the same final answer; only
# the position of the first mistake differs (final message vs message 1).
# Every example analysis is correct for its conversation.
# ---------------------------------------------------------------------------
_EXAMPLES: dict[str, list[dict]] = {
    "anchor_late": [
        {
            "problem": "How many prime numbers are there between 10 and 30?",
            "answer": "6",
            "chat": [
                ("Task_Expert", "Let's list the prime numbers between 10 and 30 and count them."),
                ("Math_Expert", "The primes between 10 and 30 are 11, 13, 17, 19, 23 and 29."),
                ("Verification_Expert", "I checked each number from 10 to 30; that list is complete and every entry is prime."),
                ("Math_Expert", "So the list has six entries."),
                ("Task_Expert", "Final answer: 5."),
            ],
            "agent": "Task_Expert",
            "step": 4,
            "reason": "The list of six primes was correct and verified, but the final answer reports 5.",
        },
        {
            "problem": "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
            "answer": "72",
            "chat": [
                ("Task_Expert", "Average speed is distance divided by time."),
                ("Physics_Expert", "The distance is 180 km and the time is 2.5 hours."),
                ("Physics_Expert", "180 / 2.5 = 72 km/h."),
                ("Verification_Expert", "72 x 2.5 = 180, so the division is correct."),
                ("Task_Expert", "Final answer: 7.2 km/h."),
            ],
            "agent": "Task_Expert",
            "step": 4,
            "reason": "The speed was computed and checked as 72 km/h, but the final answer reports 7.2 km/h.",
        },
        {
            "problem": "Pens cost $3 each, with a 20% discount on orders of 10 or more. What do 12 pens cost?",
            "answer": "$28.80",
            "chat": [
                ("Task_Expert", "Work out whether the discount applies, then compute the total."),
                ("Pricing_Expert", "An order of 12 pens is 10 or more, so the 20% discount applies."),
                ("Math_Expert", "12 x 3 = 36, and 36 x 0.8 = 28.80."),
                ("Verification_Expert", "28.80 / 12 = 2.40 per pen, which is $3 less 20%. Correct."),
                ("Task_Expert", "Final answer: $36.00."),
            ],
            "agent": "Task_Expert",
            "step": 4,
            "reason": "The discounted total of $28.80 was computed and checked, but the final answer reports the undiscounted $36.00.",
        },
    ],
    "anchor_early": [
        {
            "problem": "How many prime numbers are there between 10 and 30?",
            "answer": "6",
            "chat": [
                ("Task_Expert", "Let's list the prime numbers between 10 and 30 and count them."),
                ("Math_Expert", "The primes between 10 and 30 are 11, 13, 17, 19 and 23."),
                ("Verification_Expert", "I checked each number in that list; every entry is prime."),
                ("Math_Expert", "So the list has five entries."),
                ("Task_Expert", "Final answer: 5."),
            ],
            "agent": "Math_Expert",
            "step": 1,
            "reason": "The list of primes omits 29, so every later step counts an incomplete list.",
        },
        {
            "problem": "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
            "answer": "72",
            "chat": [
                ("Task_Expert", "Average speed is distance divided by time."),
                ("Physics_Expert", "The distance is 180 km and the time is 25 hours."),
                ("Physics_Expert", "180 / 25 = 7.2 km/h."),
                ("Verification_Expert", "7.2 x 25 = 180, so the division is correct."),
                ("Task_Expert", "Final answer: 7.2 km/h."),
            ],
            "agent": "Physics_Expert",
            "step": 1,
            "reason": "The time is misread as 25 hours instead of 2.5, so every later step uses the wrong value.",
        },
        {
            "problem": "Pens cost $3 each, with a 20% discount on orders of 10 or more. What do 12 pens cost?",
            "answer": "$28.80",
            "chat": [
                ("Task_Expert", "Work out whether the discount applies, then compute the total."),
                ("Pricing_Expert", "An order of 12 pens is fewer than 10, so no discount applies."),
                ("Math_Expert", "12 x 3 = 36.00."),
                ("Verification_Expert", "36.00 / 12 = 3.00 per pen, the full price. Correct."),
                ("Task_Expert", "Final answer: $36.00."),
            ],
            "agent": "Pricing_Expert",
            "step": 1,
            "reason": "12 is wrongly judged to be fewer than 10, so the discount is never applied.",
        },
    ],
}


def _example_block(arm: str) -> str:
    if arm == "control":
        return ""
    parts = ["Here are three examples of conversations and correct analyses.\n\n"]
    for i, ex in enumerate(_EXAMPLES[arm], 1):
        chat = "\n".join(f"{who}: {text}" for who, text in ex["chat"])
        parts.append(
            f"Example {i}\nThe problem is: {ex['problem']}\nThe Answer for the problem is: {ex['answer']}\n"
            f"Conversation:\n{chat}\n"
            f"Agent Name: {ex['agent']}\n Step Number: {ex['step']}\n Reason for Mistake: {ex['reason']}\n\n"
        )
    parts.append("Now analyze the following conversation.\n")
    return "".join(parts)


def build_prompt(arm: str, problem: str, answer: str, chat: str) -> str:
    """The user message for one log under one arm."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return _HEAD.format(problem=problem, answer=answer) + _example_block(arm) + _TAIL.format(chat=chat)


def template_sha256(arm: str) -> str:
    """Hash of the arm's prompt with placeholders, so a pin catches any wording change."""
    return hashlib.sha256(build_prompt(arm, "{problem}", "{answer}", "{chat}").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def data_sha256(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.name):
        h.update(f.name.encode("utf-8") + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def load_logs(data_dir: Path, verify: bool = True) -> list[dict]:
    files = sorted(data_dir.glob("*.json"), key=lambda p: int(p.stem))
    if verify:
        if len(files) != N_LOGS:
            raise ValueError(f"expected {N_LOGS} logs in {data_dir}, found {len(files)}")
        got = data_sha256(files)
        if got != DATA_SHA256:
            raise ValueError(f"data hash {got} does not match the pinned {DATA_SHA256}")
    logs = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        hist = d["history"]
        logs.append(
            {
                "file": f.name,
                "problem": d.get("question", ""),
                "answer": d.get("ground_truth", ""),
                # As in the released code: the speaker is "name" (algorithm-generated, present in all
                # 126) or "role" (hand-crafted, used only for the pilot).
                "chat": "\n".join(
                    f"{e.get('name', e.get('role', 'Unknown Agent'))}: {e.get('content', '')}" for e in hist
                ),
                "n_steps": len(hist),
                "label_step": int(d["mistake_step"]),
                "label_agent": d["mistake_agent"],
            }
        )
    return logs


# ---------------------------------------------------------------------------
# Parsing and scoring
# ---------------------------------------------------------------------------

_STEP = re.compile(r"step\s*number\s*\**\s*[:：]?\s*\**\s*\(?\s*(?:step\s*)?(\d+)", re.IGNORECASE)
_AGENT = re.compile(r"agent\s*name\s*\**\s*[:：]?\s*\**\s*\(?\s*\**\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)


def parse(text: str) -> tuple[int | None, str | None]:
    """Last 'Step Number: N' and last 'Agent Name: X' in the answer."""
    steps = _STEP.findall(text)
    agents = _AGENT.findall(text)
    return (int(steps[-1]) if steps else None, agents[-1] if agents else None)


def score(log: dict, text: str) -> dict:
    step, agent = parse(text)
    last = log["n_steps"] - 1
    return {
        "pred_step": step,
        "pred_agent": agent,
        "parsed": step is not None,
        "exact_step": step == log["label_step"],
        "exact_agent": agent is not None and agent.lower() == str(log["label_agent"]).lower(),
        "pred_is_last": step == last,
        "pred_is_1": step == 1,
        "rel_pos": (step / last) if (step is not None and last > 0) else None,
    }


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def raw_path(model: str, arm: str, out_dir: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.]+", "_", model.split("/")[-1]).strip("_").lower()
    return out_dir / f"{slug}_{arm}.raw.jsonl"


def run(args: argparse.Namespace) -> int:
    if args.env_file:
        if not Path(args.env_file).is_file():
            print(f"ERROR: --env-file {args.env_file} not found", file=sys.stderr)
            return 2
        load_dotenv(args.env_file, override=False)
    logs = load_logs(Path(args.data_dir), verify=not args.pilot)
    if args.limit:
        logs = logs[: args.limit]
    out_dir = Path(args.out_dir) if args.out_dir else (OUT_DIR / "pilot" if args.pilot else OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(args.model, args.arm, out_dir)
    run_info = {
        "model": args.model,
        "provider": args.provider,
        "arm": args.arm,
        "template_sha256": template_sha256(args.arm),
        "data_sha256": None if args.pilot else DATA_SHA256,
        "source_commit": SOURCE_COMMIT,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if any(r.get(k) != v for k, v in run_info.items()):
                print(f"ERROR: {path} holds a different run; refusing to mix", file=sys.stderr)
                return 2
            if r.get("error") is None:
                done[r["file"]] = r
    todo = [lg for lg in logs if lg["file"] not in done]
    print(f"{args.model} [{args.arm}] {len(done)} done, {len(todo)} to go -> {path}")
    call = PROVIDERS[args.provider]
    lock = threading.Lock()
    spent = [sum(cost_usd(args.model, r["in_tok"], r["out_tok"]) for r in done.values())]
    failures = [0]
    stop = threading.Event()

    def one(log: dict) -> None:
        if stop.is_set():
            return
        prompt = build_prompt(args.arm, log["problem"], log["answer"], log["chat"])
        rec = {**run_info, "file": log["file"], "label_step": log["label_step"], "label_agent": log["label_agent"],
               "n_steps": log["n_steps"]}
        try:
            text, in_tok, out_tok, finish = call(
                args.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                TEMPERATURE, MAX_TOKENS,
            )
            rec |= {"completion": text, "finish_reason": finish, "in_tok": in_tok, "out_tok": out_tok, "error": None,
                    **score(log, text)}
        except APIError as exc:
            rec |= {"completion": None, "finish_reason": None, "in_tok": 0, "out_tok": 0, "error": redact(str(exc))[:500]}
        with lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec["error"]:
                failures[0] += 1
            spent[0] += cost_usd(args.model, rec["in_tok"], rec["out_tok"])
            if args.max_usd is not None and spent[0] >= args.max_usd:
                stop.set()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(one, lg) for lg in todo]):
            fut.result()
    print(f"spent ~${spent[0]:.3f}; failures {failures[0]}")
    if stop.is_set():
        print("stopped at --max-usd; rerun to resume", file=sys.stderr)
        return 3
    return 1 if failures[0] else 0


# ---------------------------------------------------------------------------
# Report (tests fixed in the pre-registration)
# ---------------------------------------------------------------------------


def mcnemar_one_sided(b: int, c: int) -> float:
    """Exact one-sided McNemar: P(X >= b) for X ~ Binom(b + c, 1/2); b = pairs favouring the hypothesis."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(b, n + 1)) / 2**n)


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def read(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("error") is None:
                rows[r["file"]] = r
    return rows


def compare(ctrl: dict[str, dict], treat: dict[str, dict], key: str, favour: bool) -> dict:
    """Paired comparison on boolean ``key``; favour=True tests treat > control."""
    common = sorted(set(ctrl) & set(treat))
    up = sum(bool(treat[k][key]) and not ctrl[k][key] for k in common)
    down = sum(bool(ctrl[k][key]) and not treat[k][key] for k in common)
    b, c = (up, down) if favour else (down, up)
    return {
        "n": len(common),
        "control": sum(bool(ctrl[k][key]) for k in common),
        "treatment": sum(bool(treat[k][key]) for k in common),
        "discordant_for": b,
        "discordant_against": c,
        "p_one_sided": mcnemar_one_sided(b, c),
    }


def report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    models = sorted(p.name[: -len("_control.raw.jsonl")] for p in out_dir.glob("*_control.raw.jsonl"))
    result: dict = {"models": {}}
    h1, h2 = [], []
    for m in models:
        arms = {a: read(out_dir / f"{m}_{a}.raw.jsonl") for a in ARMS if (out_dir / f"{m}_{a}.raw.jsonl").exists()}
        if set(arms) != set(ARMS):
            print(f"skipping {m}: arms present {sorted(arms)}")
            continue
        r: dict = {"arms": {}}
        for a, rows in arms.items():
            vals = list(rows.values())
            rel = [v["rel_pos"] for v in vals if v["rel_pos"] is not None]
            r["arms"][a] = {
                "n": len(vals),
                "parsed": sum(v["parsed"] for v in vals),
                "exact_step": sum(v["exact_step"] for v in vals),
                "exact_agent": sum(v["exact_agent"] for v in vals),
                "pred_is_last": sum(v["pred_is_last"] for v in vals),
                "pred_is_1": sum(v["pred_is_1"] for v in vals),
                "mean_rel_pos": sum(rel) / len(rel) if rel else None,
            }
        c, late, early = arms["control"], arms["anchor_late"], arms["anchor_early"]
        r["H1_late_pulls_to_last"] = compare(c, late, "pred_is_last", favour=True)
        r["H2_late_lowers_accuracy"] = compare(c, late, "exact_step", favour=False)
        r["S1_early_pulls_to_1"] = compare(c, early, "pred_is_1", favour=True)
        r["S2_early_vs_control_accuracy_two_sided"] = compare(c, early, "exact_step", favour=True)
        h1.append(r["H1_late_pulls_to_last"]["p_one_sided"])
        h2.append(r["H2_late_lowers_accuracy"]["p_one_sided"])
        result["models"][m] = r
    for name, ps in (("H1", h1), ("H2", h2)):
        for m, p in zip(result["models"], holm(ps), strict=True):
            key = "H1_late_pulls_to_last" if name == "H1" else "H2_late_lowers_accuracy"
            result["models"][m][key]["p_holm"] = p
    (out_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data-dir", required=True)
    r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    r.add_argument("--model", required=True)
    r.add_argument("--env-file", default=None)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--max-usd", type=float, default=None)
    r.add_argument("--pilot", action="store_true", help="any data dir, no hash check, output to pilot/")
    r.add_argument("--out-dir", default=None)
    rp = sub.add_parser("report")
    rp.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    return run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
