"""Step-only grounding metric (env/grounding.py)."""

import pytest

from env.grounding import MAX_RANGE, cited_steps, keyword_hit, step_hit

EN_DASH = chr(0x2013)


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ("Step 3 returned nothing relevant.", {3}),
        ("step3 shows it", {3}),
        ("STEP #4 contradicts the claim", {4}),
        ("Steps 2 and 3 were never read", {2, 3}),
        ("steps 2, 4 or 5", {2, 4, 5}),
        ("Steps 2, and 6", {2, 6}),
        ("Steps 2-4 skipped the document", {2, 3, 4}),
        (f"Steps 2{EN_DASH}4", {2, 3, 4}),
        ("steps 1 to 3", {1, 2, 3}),
        ("In Step 1 it searched; in step 5 it answered", {1, 5}),
        ("Step 12 shows", {12}),
        ("The agent searched once.", set()),
        ("", set()),
        ("footstep 3 is not a step citation", set()),
        ("stepped 3 times", set()),
        ("Step 3 to confirm", {3}),
    ],
)
def test_cited_steps(evidence, expected):
    assert cited_steps(evidence) == expected


def test_none_evidence_is_empty():
    assert cited_steps(None) == set()  # type: ignore[arg-type]


def test_huge_range_keeps_endpoints_only():
    assert cited_steps(f"steps 1-{MAX_RANGE + 1}") == {1, MAX_RANGE + 1}
    assert cited_steps(f"steps 1-{MAX_RANGE}") == set(range(1, MAX_RANGE + 1))


def test_reversed_range_keeps_endpoints_only():
    assert cited_steps("steps 5-2") == {2, 5}


def test_step_hit_uses_word_boundaries():
    # compute_reward's substring check counts "step 12" as a hit for step 1.
    assert not step_hit("Step 12 contradicts the claim", 1)
    assert step_hit("Step 12 contradicts the claim", 12)


def test_step_hit_ignores_wording():
    assert step_hit("The answer in Step 2 was never checked", 2)
    assert not step_hit("The answer in Step 2 was never checked", 3)


def test_step_hit_none_label():
    assert not step_hit("Step 1", None)


def test_keyword_hit():
    assert keyword_hit("It read the PARIS doc", "paris")
    assert not keyword_hit("It read the doc", "paris")
    assert not keyword_hit("anything", None)
    assert not keyword_hit("anything", "")
    assert not keyword_hit(None, "paris")  # type: ignore[arg-type]


def test_keyword_hit_is_case_insensitive_both_ways():
    assert keyword_hit("it read the paris doc", "Paris")
