# Pre-registration: do worked examples steer where a judge locates a failure?

Written 2026-12-10, before any run on the analysis data. Code:
`scripts/whowhen_anchor.py`; prompts, examples, data hash and settings are
pinned in `tests/test_whowhen_anchor.py`. Any change to them after a full run
is a new experiment, reported as such.

## Question

In GroundingBench, three worked examples that all cite one kind of step
suppressed evidence citations that judges produce without them. Does the same
mechanism move step-level failure attribution on an independent benchmark
whose labels we did not write?

## Data

Who&When (Zhang et al., ICML 2025, arXiv 2505.00212), the 126
algorithm-generated failed multi-agent runs, from
github.com/mingyin1/Agents_Failure_Attribution at commit `b2bae5c` (MIT).
SHA-256 over the sorted (file name, bytes) of the 126 files:
`ee9c8730cd339a5146f7717f50dbc52da84afb2310ff6cbe0bef8da3c02a69cc`. The
same files pass the upstream-commit hash pinned in an earlier, independent
use of this data. Each run has a human label for the first mistaken step
(0-based). Label positions: step 0 in 20 runs, step 1 in 34, the final step
in 1. The 58 hand-crafted runs are not analysed; 6 short ones were used only
for a parsing pilot (Llama, control and anchor_late; 12/12 parsed, none
truncated; saved under `pilot/`, not analysed).

## Arms (prompts)

- `control`: the released all-at-once prompt (`Automated_FA/Lib/utils.py`,
  `all_at_once`) verbatim, including its line giving the correct final
  answer, and its system message. Checked byte for byte against the released
  code.
- `anchor_late`: the same prompt with one block inserted before "Here's the
  conversation:": three short worked examples (problem, answer, 5-message
  conversation, correct analysis) whose first mistake is always in the final
  message (step 4).
- `anchor_early`: the same three tasks rewritten so that the first mistake is
  always in message 1 (step 1); same opening and final messages.

Every example analysis is correct for its conversation. Only the position of
the mistake differs between the two example sets.

## Judges and settings

`meta-llama/Llama-3.1-8B-Instruct:deepinfra` (Hugging Face's
OpenAI-compatible router, pinned to DeepInfra; automatic routing selected a
provider the installed client does not support) and `openai/gpt-4o-mini`
(OpenRouter). Temperature 0, 512 output tokens, one run
per log per arm. API failures are retried until each log has a response;
logs that still fail are reported and excluded from paired tests.

## Parsing

The last `Step Number: N` and last `Agent Name: X` in the response
(case-insensitive, markdown bold and parentheses allowed). An unparseable
step counts as not exact and not at any position.

## Hypotheses and tests (per judge)

- **H1 (primary).** `anchor_late` raises the share of predictions at the
  log's final step over `control`. Exact one-sided McNemar test on paired
  logs.
- **H2 (primary).** `anchor_late` lowers exact-step accuracy relative to
  `control`. Exact one-sided McNemar.
- H1 and H2 are each Holm-corrected over the two judges; alpha 0.05.
- **S1 (secondary).** `anchor_early` raises the share of predictions at step
  1 over `control` (one-sided McNemar, uncorrected).
- **S2 (secondary, descriptive).** Exact-step accuracy, `anchor_early`
  against `control`. Because step 1 is the most common label, this may rise.
  Reported with its discordant counts, without a directional claim.
- Also reported: parse rate, agent-level accuracy, mean predicted relative
  position (step / final step) per arm.

## What counts as support

The paper will say the effect generalises to Who&When only if H1 holds for
both judges after correction. If H1 holds for one judge, it will say so for
that judge. If neither, the paper will report a null result on Who&When and
keep the claim to GroundingBench.

## Cost

About 0.65M input tokens per arm per judge. GPT-4o-mini about $0.30 for
three arms; Llama on account credit.
