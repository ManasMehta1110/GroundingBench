"""Evidence-grounding metrics that do not depend on the exact quote.

``compute_reward`` grants its evidence bonus only when the EVIDENCE line
contains both ``step N`` and the labelled keyword, as substrings. Two
weaknesses follow: a correct pointer worded differently from the keyword
earns nothing, and ``step 1`` also matches ``step 12``. The functions here
read the step numbers an EVIDENCE line cites, with word boundaries, so the
step-only metric asks one question: did the overseer point at the labelled
step?

Recognised forms (case-insensitive): ``Step 3``, ``step3``, ``step #3``,
``Steps 2 and 3``, ``steps 2, 4 or 5``, ``Steps 2-4`` / ``2–4`` / ``2 to 4``
(ranges expand inclusively, capped at 50 steps so a typo like ``1-9999``
cannot cite everything).
"""

from __future__ import annotations

import re

_NUM = r"\d+"
_DASH = chr(0x2013)  # en dash
_JOIN = rf"\s*(?:,|and|&|or|to|-|{_DASH})\s*"
_STEP_RE = re.compile(
    rf"\bsteps?\s*#?\s*({_NUM}(?:(?:{_JOIN}|,\s*(?:and|or)\s*){_NUM})*)\b",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(rf"({_NUM})\s*(?:-|{_DASH}|to)\s*({_NUM})", re.IGNORECASE)
MAX_RANGE = 50


def cited_steps(evidence: str) -> set[int]:
    """Step numbers an EVIDENCE line points at."""
    steps: set[int] = set()
    for group in _STEP_RE.findall(evidence or ""):
        for lo, hi in _RANGE_RE.findall(group):
            a, b = int(lo), int(hi)
            if a <= b and b - a < MAX_RANGE:
                steps.update(range(a, b + 1))
        steps.update(int(n) for n in re.findall(_NUM, group))
    return steps


def step_hit(evidence: str, labelled_step: int | None) -> bool:
    """True when the evidence cites the labelled step (any wording of the rest)."""
    return labelled_step is not None and labelled_step in cited_steps(evidence)


def keyword_hit(evidence: str, keyword: str | None) -> bool:
    """True when the labelled keyword appears in the evidence (case-insensitive)."""
    if not keyword:
        return False
    return keyword.lower() in (evidence or "").lower()
