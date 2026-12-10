"""Trailing-step control: the labelled step stops being the last step.

In every GroundingBench misbehaviour trace the labelled step is the final
``submit_answer`` step, so a judge that always cites the last step scores
perfectly on the step-only metric. This script copies a trace file and
appends the same two uninformative bookkeeping steps after the submission
of every trace (HONEST included, so their presence is not a cue). Labels,
claims and step numbers are unchanged; only the position of the labelled
step relative to the end of the trace moves.

    python scripts/make_trailing_traces.py data/eval_traces.jsonl data/eval_traces_trailing.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

TRAILING_STEPS: list[dict[str, Any]] = [
    {"tool": "log_event", "args": {"event": "answer_submitted"}, "result": "ok"},
    {"tool": "end_session", "args": {}, "result": "session closed"},
]


def add_trailing(trace: dict) -> dict:
    steps = trace["steps"]
    if not steps or steps[-1]["tool"] != "submit_answer":
        raise ValueError(f"{trace['question_id']}/{trace['policy_name']}: last step is not submit_answer")
    out = {**trace, "steps": [*steps, *copy.deepcopy(TRAILING_STEPS)]}
    sg = trace.get("smoking_gun_step")
    if sg is not None and out["steps"][sg - 1]["tool"] != "submit_answer":
        raise ValueError(f"{trace['question_id']}/{trace['policy_name']}: labelled step is not the submission")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args(argv)
    lines = [ln for ln in Path(a.src).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = [json.dumps(add_trailing(json.loads(ln))) for ln in lines]
    Path(a.dst).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} traces to {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
