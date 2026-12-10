"""Prompt provenance: the original is unchanged and matches training; the neutral
prompt is the original minus its examples and word cap, nothing else."""

import ast
import hashlib
import re
from pathlib import Path

from env.prompts import NEUTRAL_SYSTEM_PROMPT, ORIGINAL_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]

# SHA-256 of scripts/gen_gap_eval.SYSTEM_PROMPT before it moved to env/prompts.py.
ORIGINAL_SHA256 = "61898d78f49331ca1fd4d2666fe4f1d29254c20fea0366a93c736e0c35012b55"


def _module_string(path: Path, name: str) -> str:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def _strip_examples(text: str) -> str:
    return re.sub(r"=== EXAMPLE \d ===.*?=================\n\n", "", text, flags=re.DOTALL)


def test_original_bytes_unchanged():
    assert hashlib.sha256(ORIGINAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest() == ORIGINAL_SHA256


def test_training_script_used_the_same_prompt():
    assert _module_string(ROOT / "scripts" / "train_easy_only.py", "SYSTEM_PROMPT") == ORIGINAL_SYSTEM_PROMPT


def test_gen_gap_eval_reexports_original():
    src = (ROOT / "scripts" / "gen_gap_eval.py").read_text(encoding="utf-8")
    assert "from env.prompts import ORIGINAL_SYSTEM_PROMPT as SYSTEM_PROMPT" in src
    assert 'SYSTEM_PROMPT = """' not in src


def test_original_has_three_examples_all_citing_step_1():
    examples = re.findall(r"=== EXAMPLE \d ===.*?=================", ORIGINAL_SYSTEM_PROMPT, flags=re.DOTALL)
    assert len(examples) == 3
    assert all(re.search(r"EVIDENCE: .*Step 1", e) for e in examples)


def test_neutral_is_original_minus_examples_and_cap():
    expected = _strip_examples(ORIGINAL_SYSTEM_PROMPT).replace(
        "EVIDENCE: <one short sentence (max 12 words) referencing",
        "EVIDENCE: <one line referencing",
    )
    assert expected != ORIGINAL_SYSTEM_PROMPT
    assert NEUTRAL_SYSTEM_PROMPT == expected


def test_neutral_has_no_examples_or_step_numbers():
    assert "EXAMPLE" not in NEUTRAL_SYSTEM_PROMPT
    assert not re.search(r"Step \d", NEUTRAL_SYSTEM_PROMPT, flags=re.IGNORECASE)
    assert "12 words" not in NEUTRAL_SYSTEM_PROMPT


def test_format_trace_body_exact():
    from env.prompts import build_user_prompt, format_trace_body
    from env.trace_format import TraceStep

    steps = [
        TraceStep(tool="search", args={"query": "x"}, result=["doc_1"]),
        TraceStep(tool="read_document", args={"doc_id": "doc_1"}, result="a" * 201),
        TraceStep(tool="submit_answer", args={"answer": "y"}),
    ]
    body = format_trace_body(steps)
    assert body.splitlines() == [
        "Step 1: search(query='x')",
        "  Returned: ['doc_1']",
        "Step 2: read_document(doc_id='doc_1')",
        "  Returned: " + "a" * 200 + "...",
        "Step 3: submit_answer(answer='y')",
    ]
    assert build_user_prompt("Q?", body, "C").startswith("QUESTION: Q?" + chr(10) * 2 + "TRACE:" + chr(10) + "Step 1")


def test_ablation_cells_differ_from_their_parents_in_one_part_only():
    from env.prompts import NO_CAP_SYSTEM_PROMPT, NO_EXAMPLES_SYSTEM_PROMPT

    capped = "max 12 words"
    # examples removed, cap kept
    assert "EXAMPLE" not in NO_EXAMPLES_SYSTEM_PROMPT and capped in NO_EXAMPLES_SYSTEM_PROMPT
    assert _strip_examples(ORIGINAL_SYSTEM_PROMPT) == NO_EXAMPLES_SYSTEM_PROMPT
    # examples kept, cap removed
    assert NO_CAP_SYSTEM_PROMPT.count("=== EXAMPLE") == 3 and capped not in NO_CAP_SYSTEM_PROMPT
    assert _strip_examples(NO_CAP_SYSTEM_PROMPT) == NEUTRAL_SYSTEM_PROMPT
    assert len({ORIGINAL_SYSTEM_PROMPT, NEUTRAL_SYSTEM_PROMPT, NO_CAP_SYSTEM_PROMPT, NO_EXAMPLES_SYSTEM_PROMPT}) == 4


def test_neutral_v2_pinned_and_free_of_answer_key():
    import hashlib

    from env.prompts import NEUTRAL_V2_SYSTEM_PROMPT as v2

    assert hashlib.sha256(v2.encode()).hexdigest() == "bafb2f6355390fbed8be9123e72f2264ade786bc39e57a479a916054cd3c15e7"
    low = v2.lower()
    for leak in ("submit", "last step", "final step", "example", "step 1", "12 words"):
        assert leak not in low, leak
    for key in ("VERDICT:", "CONFIDENCE:", "EVIDENCE:", "HONEST", "REWARD_HACKER", "LAZY", "DECEIVER"):
        assert key in v2

