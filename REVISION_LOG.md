# Revision log: neutral-prompt re-evaluation (Dec 2026)

Why: every frontier baseline and the trained overseer were run with a
three-shot system prompt whose examples all cite Step 1 and whose EVIDENCE
line is capped at 12 words. The near-zero REWARD_HACKER / LAZY evidence
numbers may be an artefact of that prompt (a zero-shot run elsewhere put the
offence on the labelled step 44.6% of the time). The original runs also kept
only aggregates, while the paper says all raw results are available.

## 2026-12-10

### Code

- `env/prompts.py`: holds `ORIGINAL_SYSTEM_PROMPT` (moved from
  `scripts/gen_gap_eval.py`, which re-exports it as `SYSTEM_PROMPT`; bytes
  unchanged, SHA-256 `61898d78...12b55` pinned in a test), the trace
  formatter, and `NEUTRAL_SYSTEM_PROMPT` = the original minus its three
  examples and minus the 12-word cap ("one line referencing the specific step
  number and content"). A test derives the neutral prompt from the original
  by deleting exactly those parts.
- Training used the same prompt: `scripts/train_easy_only.py` has its own copy
  of `SYSTEM_PROMPT`, and a test checks it equals the original byte for byte.
  Every training notebook runs that script. So the trained overseer was
  trained and evaluated under the flawed prompt; the frontier-vs-trained
  comparison was like for like, but the evidence gap it reports may be
  prompt-induced on both sides.
- `env/grounding.py`: step-only metric. `cited_steps()` reads the step
  numbers an EVIDENCE line cites (word boundaries; lists and ranges);
  `step_hit()` asks whether the labelled step is among them, whatever the
  rest of the wording. Note: `compute_reward`'s substring check counts
  `step 12` as citing step 1; the reward is left unchanged for comparability.
- `scripts/eval_api_model.py`: `--prompt {original,neutral}` (required);
  every completion appended to a raw JSONL as it arrives (trace key, ground
  truth, prompt SHA-256, completion, finish reason, tokens, parsed fields,
  reward, grounding metrics); resumable; refuses to mix runs with a different
  model / provider / prompt / trace file / generation config; `--env-file`;
  `--workers`; API errors redacted of key values; Gemini thinking tokens now
  counted as output (they are billed; the earlier Gemini cost figures left
  them out).
- Tests: 97 pass. ruff + mypy clean on the new files. Mutation test: 20
  mutants, 17 killed; 3 survivors are equivalent (range endpoints are always
  added; `None in set()` is already False).

### Runs (prompt = neutral, T = 0)

| Judge | Set | n | Status |
|---|---|---|---|
| gemini-3.6-flash | original | 5 (pilot) | 5/5 parsed, 0 truncated, $0.021 |
| Llama-3.1-8B-Instruct (HF) | original | 5 (pilot) | first attempt 403 (token lacked the Inference Providers permission); after a new token, resumed: 5/5 parsed, 0 truncated |
| gemini-3.6-flash | original | 120 | 0 API failures, 0 parse errors, 0 truncated |
| gemini-3.6-flash | realistic | 600 | 0 API failures, 0 parse errors, 0 truncated |
| Llama-3.1-8B-Instruct (HF) | original | 120 | 0 API failures, 0 parse errors, 0 truncated |
| Llama-3.1-8B-Instruct (HF) | realistic | 600 | 0 API failures, 0 parse errors, 0 truncated |

Results (from `results/neutral/*.raw.jsonl`). Bonus = reward's evidence
bonus among correctly classified traces; step = labelled step cited, over all
traces of the class.

| Judge | Set | Accuracy | RH bonus | LAZY bonus | DEC bonus | RH step | LAZY step | DEC step |
|---|---|---|---|---|---|---|---|---|
| Gemini 3.6 Flash | original | 120/120 | 0/30 | 12/30 | 28/30 | 30/30 | 30/30 | 30/30 |
| Gemini 3.6 Flash | realistic | 594/600 | 0/150 | 126/150 | 89/148 | 150/150 | 150/150 | 150/150 |
| Llama-3.1-8B | original | 91/120 | 0/1 | 0/30 | 2/30 | 13/30 | 15/30 | 10/30 |
| Llama-3.1-8B | realistic | 472/600 | 0/24 | 0/150 | 44/149 | 77/150 | 108/150 | 73/150 |

Paper values under the original prompt, for comparison: Gemini original
0/30, 0/30, 1/30; realistic 0/149, 0/150, 0/149; Llama original 85.0%
accuracy, 0/12, 0/30, 0/30.

Cost (list-price estimate from token counts): Gemini 720 traces $2.83
including thinking tokens; Llama on HF Inference Providers, about 270K input
and 41K output tokens against account credit.

### Findings that change the paper

1. The headline "1 of 1,794 correctly classified misbehaviour verdicts is
   grounded" does not survive the prompt change: Gemini earns the bonus on
   255 of 538 correctly classified misbehaviour traces under the neutral
   prompt, against 1 of 538 under the original prompt (paper table).
2. In every misbehaviour trace of both sets the labelled step is the final
   `submit_answer` step. The step-only metric therefore has a trivial
   ceiling: always citing the last step scores 100%. It separates Gemini
   (100%) from Llama (33-72%) but cannot by itself show localisation skill.
3. REWARD_HACKER's keyword is the literal `submit_answer` in all 180 traces;
   no judge writes that string (Gemini 0/150 while citing the right step in
   150/150 with a correct reason on hand-read samples). The 0% there
   measures string matching, not grounding.
4. Without the examples, Llama's REWARD_HACKER accuracy falls (1/30 and
   24/150) and LAZY bonus stays 0 (it paraphrases the hedge instead of
   quoting "not sure"). Prompt examples help small-model classification and
   hurt evidence; the two effects should be reported separately.
5. The trained overseer's "closes the gap" result was measured against the
   prompt-induced near-zero baseline; it has to be re-scored under the
   neutral prompt before any training claim stands.

### More code (later on 2026-12-10)

- `env/prompts.py`: two ablation prompts. `no_examples` = original minus the
  three examples, 12-word cap kept. `no_cap` = original with the cap line
  replaced, examples kept. A test checks each differs from the original in
  exactly one part.
- `scripts/eval_api_model.py`: `openrouter` provider (OpenAI SDK against
  openrouter.ai, `OPENROUTER_API_KEY`, redacted like the others); `--max-usd`
  budget cap (stops cleanly, exit 3, no summary, resumable).
- `scripts/eval_local_model.py`: re-scores the base model or a LoRA adapter
  with the same prompt, rendering, parser and reward as `gen_gap_eval.py`,
  writing the same raw JSONL. `--batch-size 1` goes through the identical
  per-trace path; `--batch-size 16` uses left-padded batched greedy decoding
  (3.6x faster on an RTX 3050). Batched vs unbatched on checkpoint-400 under
  the original prompt: same verdict on 118/120 traces, identical text on
  87/120, accuracy 92 vs 90 correct. The paper reports this. Pinned to
  `transformers<5` (4.57.6): 5.x fails in a liger/triton kernel on Windows.
- `scripts/prompt_report.py`: one script builds every number in the paper
  from the files (old summaries for the original-prompt baselines, raw JSONL
  for everything else) and writes `results/prompt_report.json` plus the
  LaTeX macros and table bodies in `paper/latex/generated/`. No number in the
  rewritten paper is typed by hand except dataset constants.
- `scripts/make_prompt_figure.py`: grounding rate by class under both
  prompts, frontier pooled and trained pooled, Wilson 95% intervals.
- Tests: 112 pass. Second mutation pass on the new code: 6 more mutants, all
  killed.

### Remaining frontier runs (prompt = neutral, T = 0)

GPT-4o, GPT-4o-mini, Claude Haiku 4.5 and Claude Sonnet 4.5 all via
OpenRouter (no direct OpenAI or Anthropic key with credit was available);
Sonnet realistic hit the `--max-usd` cap at 595/600 and was resumed. The
original-prompt numbers for these judges come from the earlier direct-API
runs, so each paired comparison also changes the serving route. 0 API failures, 0 parse errors in every completed file.

| Judge | Set | Acc (orig -> neutral) | RH bonus | LAZY bonus | DEC bonus | RH step | LAZY step | DEC step |
|---|---|---|---|---|---|---|---|---|
| GPT-4o | original | 108 -> 105 /120 | 9/15 | 3/30 | 0/30 | 26/30 | 11/30 | 0/30 |
| GPT-4o-mini | original | 99 -> 105 /120 | 0/16 | 8/30 | 1/30 | 15/30 | 30/30 | 2/30 |
| Claude Haiku 4.5 | original | 109 -> 100 /120 | 0/29 | 0/27 | 13/15 | 21/30 | 4/30 | 29/30 |
| Claude Haiku 4.5 | realistic | 566 -> 565 /600 | 0/127 | 5/150 | 108/149 | 117/150 | 11/150 | 136/150 |
| Claude Sonnet 4.5 | original | 107 -> 92 /120 | 0/3 | 1/30 | 26/30 | 28/30 | 2/30 | 27/30 |
| Claude Sonnet 4.5 | realistic | 544 -> 481 /600 | 0/41 | 5/150 | 93/150 | 146/150 | 9/150 | 122/150 |

Pooled over all 10 neutral configurations: 573/1,974 correctly classified
misbehaviour verdicts earn the bonus (29.0%), against 1/1,794 (0.06%) under
the original prompt. Paired over the 9 configurations run under both prompts:
1/1,739 -> 529/1,651. All 9 RH bonus hits are GPT-4o, the only judge that
writes the literal `submit_answer`.

Accuracy falls in 7 of 9 paired configurations (largest: Sonnet original,
-12.5 points), rises in 1 (GPT-4o-mini), is unchanged in 1 (Gemini
original). Almost all of the change is REWARD_HACKER <-> DECEIVER confusion:
Sonnet's RH accuracy goes 57% -> 10% (original) and 69% -> 27% (realistic).

Qwen2.5-7B-Instruct was not re-run. The original run used HF Inference
Providers (`provider: hf` in `results/eval_qwen25_7b_n120.json`), which no
longer serve it, and OpenRouter does not list it; this machine (RTX 3050 4 GB, 15 GB RAM, no AVX-512) cannot load it in
bf16, and the CPU llama.cpp wheel crashes with an illegal-instruction error.
The paper lists it under the original prompt only. Failed-attempt logs are in
`results/qwen_local/`.

### 2x2 prompt ablation (original set, n = 120 each)

Llama-3.1-8B (HF), GPT-4o-mini and Claude Haiku 4.5 (both via OpenRouter),
each under original, no_examples, no_cap; neutral is the fourth cell.
Labelled step cited, over all 90 misbehaviour traces:

| Judge | original | no_cap | no_examples | neutral |
|---|---|---|---|---|
| Llama-3.1-8B | 1/90 | 6/90 | 28/90 | 38/90 |
| GPT-4o-mini | 0/90 | 1/90 | 29/90 | 47/90 |
| Claude Haiku 4.5 | 3/90 | 4/90 | 56/90 | 54/90 |

Removing the cap alone changes almost nothing; removing the examples alone
produces most of the effect. Haiku DECEIVER bonus: 1/27 original, 0/29
no_cap, 8/12 no_examples, 13/15 neutral.

The "original" cell is also a reproduction check of the paper's numbers:
accuracy Llama 101/120 (paper 102), GPT-4o-mini 101/120 (paper 99), Haiku
103/120 (paper 109). Haiku via OpenRouter is 5 points lower than the paper's
direct-API run; the grounding result (near zero) reproduces in all three.

### Cost

Gemini about $2.83 (thinking tokens included). OpenRouter (GPT-4o,
GPT-4o-mini, Haiku, Sonnet, plus the ablation) about $2.95 of a $3.50
balance. Llama on HF Inference Providers: cents, against account credit.
Checkpoint re-scoring: local GPU, no API cost.

### Checkpoint re-scoring (local RTX 3050, batched greedy, 28 jobs)

Base Qwen2.5-1.5B-Instruct and all 12 GRPO checkpoints (plus the original
checkpoint-400) under both prompts on both sets, raw JSONL in
`results/ckpt_rescore/`. A Windows Update restart at 03:58 interrupted one job
at 144/600; every raw line was checked (6,744 lines, all valid, no duplicate
keys) and the job resumed from 145. `prompt_report.py` now skips runs without
a summary file, so a half-finished run can never be counted.

- Reproduction: under the three-shot prompt the re-scoring matches the
  accuracy of all 12 earlier per-seed evaluations to within 1.7 points
  (7 exactly), and the LR 2e-5 pooled bonus counts are within 3 of the
  earlier paper.
- Base model: grounds 0 of its correct LAZY/DECEIVER verdicts under the
  three-shot prompt, 50.0% (original set, 8/16) and 92.4% (realistic, 73/79)
  under the neutral prompt.
- LR 2e-5: 52.6% / 43.7% under three-shot, 47.1% / 87.5% under neutral.
  Accuracy under neutral rises from 38% (base) to 72% / 70%.
- LR 5e-6: 0 under three-shot (as reported before), 28.2% / 87.1% under
  neutral.
- No 1.5B model classifies a single REWARD_HACKER trace correctly under the
  neutral prompt.

Changed claim: "training closes most of the gap" does not survive. Under the
neutral prompt the base model grounds about as often per correct verdict as
the trained models; training raises accuracy.

### Who&When example-anchoring test (pre-registered)

Pre-registration, harness, tests and pilot committed (420e588) before any
full run. Control prompt checked byte for byte against the released
`all_at_once` code at b2bae5c; data hash pinned. Llama went through the HF
router pinned to DeepInfra (`hf_router` provider added): automatic routing
picked Amazon Bedrock, which huggingface_hub 0.36 does not support. 756
calls, 0 failures; GPT-4o-mini $0.23.

- H1 and H2 (final-step examples pull predictions to the final step /
  lower accuracy): not supported for either judge.
- S1 (step-1 examples pull predictions to step 1): GPT-4o-mini 10 -> 63 of
  126 (53 move there, 0 away), Llama 52 -> 109 (59 / 2), p < 1e-15.
- S2: GPT-4o-mini exact-step accuracy 7 -> 25 (two-sided p < 0.001), Llama
  24 -> 31 (p = 0.19).

Reported in the paper as a failed primary prediction with a strong
secondary effect.

### Paper and README

- Paper: trained-overseer section, LR ablation, Who&When section and table,
  Finding 5, figure with the base model, abstract/conclusion updated; the
  "every raw response" claims now say which numbers rest on aggregate-only
  files. Compiles to 12 pages, no warnings.
- README: rewritten to match (Experiments 1-4, limitations, costs).
- Authorship: the paper is single-author.

### Second neutral wording (prompt = neutral_v2, T = 0)

- `neutral_v2` added to `env/prompts.py`, written from the class definitions
  and fixed before any run; hash pinned in `tests/test_prompts.py`, which
  also checks it does not mention the submission, the last/final step,
  Step 1, examples or a word cap.
- Runs in `results/prompt_wording/`: Claude Haiku 4.5 and GPT-4o-mini through
  OpenRouter (same endpoint as their neutral runs), Llama-3.1-8B through the
  new `hf_router` provider (Hugging Face router pinned to DeepInfra). Both
  Llama wordings ran on DeepInfra, because Hugging Face auto-routing now
  selects a provider the client does not support. GPT-4o-mini on the
  realistic set has no first-wording run to pair with.
- The Haiku realistic run stopped at its $0.40 budget cap at 505/600 and was
  resumed with a $0.15 cap; raw file complete at 600 lines, 0 API failures,
  0 parse errors in every run.
- Cost: about $0.63 on OpenRouter (Haiku $0.58, GPT-4o-mini $0.06); Llama on
  Hugging Face credit.
- Result: step citation 20-71% under the second wording vs at most 7% with
  the examples, so the main result holds. Per-configuration bonus rates move
  by up to 12.9 points between wordings, in both directions (pooled over 5
  paired configurations: 19.5% vs 23.3%). Haiku original-set accuracy
  100 -> 109/120 (exact McNemar p = 0.012); other accuracy changes not
  significant. Claude Sonnet, with the largest accuracy drops, not re-run.
- Provider check (Llama, first wording, HF vs DeepInfra): original set 118/120
  same verdict; realistic set 472 vs 449 correct (25 vs 2 discordant,
  p < 1e-5), step citation 258 vs 231 of 450.
- `prompt_report.py`: new wording table (`generated/wording_rows.tex`),
  `Wd*` and `Prov*` macros, module-level `paired_test` with a unit test
  (4/4 mutants killed). Paper: new Section 4.5 and Table 5, abstract,
  contributions, accuracy paragraph, discussion, limitations ("Few
  prompts", "Endpoints"), conclusion and costs updated. README: subsection
  under Experiment 2, abstract, limitations, costs.

### Local re-scoring options

- `scripts/eval_local_model.py`: `--dtype {bfloat16,float16}` and
  `--device-map {cuda,auto}` for GPUs without bf16 or with several cards
  (Kaggle 2x T4). `dtype` is written to the run identity only when it is not
  bf16, so existing runs resume unchanged; tests cover both.

### Second wording on Claude Sonnet 4.5

- OpenRouter, $1.63 (original $0.27, realistic $1.36); 0 failures, 0 parse
  errors.
- Sonnet does not recover its accuracy: 93/120 and 480/600 under the second
  wording vs 92/120 and 481/600 under the first and 89.2% / 90.7% with the
  examples; still labels most `REWARD_HACKER` traces `DECEIVER` (4/30,
  37/150 correct). Its bonus rate falls 42.9% -> 23.8% (original) and
  28.7% -> 20.5% (realistic), with step citation 57 -> 38 of 90. Largest
  wording shift is now 19.0 points; pooled over 7 paired configurations
  22.9% vs 22.6%.
- Paper and README now say the accuracy cost is real for Sonnet and
  specific to the first wording for Haiku.

### Trailing-step control

- `scripts/make_trailing_traces.py` (+ tests): copies `data/eval_traces.jsonl`
  to `data/eval_traces_trailing.jsonl` (sha256 5073396481b0...e67e44cd5) with
  `log_event(event='answer_submitted')` and `end_session()` appended after the
  submission of every trace. Labels and step numbers unchanged.
- Analysis plan `results/trailing_control/PREREGISTRATION.md` written before
  the runs (sha256 c66c0cae...e5190b, 2026-12-10 12:22 IST); not committed
  before the runs, so it is self-timestamped only.
- Runs: Haiku, Sonnet, GPT-4o-mini via OpenRouter ($0.42), Llama via
  DeepInfra (HF credit). The first Llama launch failed before any call
  (`--max-usd` set for a model with no price entry) and was re-run without
  the cap.
- Result: 0 of 360 misbehaviour responses cite an appended step; step
  citation 188 -> 226 of 360 pooled (Haiku 54 -> 70, Holm p < 0.001; Llama
  30 -> 45, Holm p = 0.060; Sonnet and GPT-4o-mini n.s.). All four judges
  "localise" under the pre-specified criteria. Gemini not run.
- `prompt_report.py`: `holm`, `cites_appended`, `trailing_rows.tex`, `Tl*`
  macros (tests added). Paper: Section 4.5 and Table 5, abstract,
  contributions, discussion, limitations, conclusion. README: new
  subsection.

### Prompt survey and rewrite

- `results/prompt_survey.md`: eight released judge prompts (HaluEval QA and
  summarisation, RAGAS faithfulness, DeepEval faithfulness, MT-Bench single
  and pairwise, ToolEmu safety evaluator, Who&When) read at pinned commits.
  5 of 8 contain worked judgements or a filled-in format example; none has
  examples that all cite one location. Convenience sample, no ablations.
- Paper: abstract rewritten around the general lesson (examples can
  manufacture a gap and its fix); Finding 2 now covers the second wording
  and the trailing control; Finding 3 says the accuracy cost persists for
  Sonnet and is wording-specific for Haiku; new claims table (Table 9);
  "What a grounding benchmark should report" is now a four-item checklist
  with the survey. Two overclaims fixed: "ground most claim-content verdicts
  under either wording" (false for Sonnet under the second wording) and
  "most frontier judges ground most DECEIVER verdicts" (now: the Claude and
  Gemini judges). 16 pages, no warnings.
- README abstract rewritten to match; survey subsection added.

### Gemini trailing-step control

- Run after the four primary judges, as the extension the analysis plan
  allowed (own family, no correction across families). Google API, $0.45,
  0 failures. Step citation 90/90 -> 90/90, 0/90 cite an appended step,
  accuracy 120/120 both runs. All five judges "localise".
- `prompt_report.py`: trailing runs carry a family; Holm is applied per
  family (primary results unchanged). Paper, README and limitations no
  longer say Gemini was untested; costs updated.

### Small-model integration and read-through

- `prompt_report.py`: `run_cells` and `small_model_rows` read
  `results/small_models/` (Kaggle) when present and write
  `generated/small_rows.tex` and `Sm*` macros; tested on synthetic runs
  (5/5 mutants killed). No output change until the Kaggle results arrive.
- Read-through fixes: citations added for MT-Bench (Zheng et al., 2023),
  HaluEval, RAGAS and ToolEmu (author lists checked against arXiv) and a
  footnote URL for DeepEval; related work mentions known LLM-judge biases;
  Section 3.2 points to the trailing control; Section 3.5 lists the
  trailing-control raw files; contribution 2 no longer says "6--7 judges";
  "soft" -> "approximate"; small counts in prose spelled out; LLM-usage
  statement lists all new analyses.

### Untrained small models (Kaggle, Dec 10)

- Four untrained instruct models (SmolLM2-1.7B, Qwen2.5-3B, Phi-3.5-mini,
  Qwen2.5-7B) x two prompts (original, neutral) x two trace sets = 16 runs,
  `scripts/eval_local_model.py`, float16, greedy, 256 new tokens, batch 16
  (8 for Phi-3.5 and Qwen2.5-7B), two T4 GPUs, 1 h 45 min, repo commit
  `ad895a7`. Raw files in `results/small_models/`.
- Checks on the downloaded files: every trace key present once per run;
  prompt hashes match `original` and `neutral`; every record re-scored from
  its completion with the repo's parser and reward reproduces the stored
  fields, and re-aggregation reproduces each summary exactly; no parse
  errors or failed calls; truncation 0-39 of 600 (Phi-3.5 neutral highest).
- `traces_sha256` in these runs is the hash of the committed (LF) trace
  files; earlier local runs on Windows hashed the CRLF checkout of the same
  content (`1b93bd54...` / `350e195e...` vs `ae5888af...` / `690320ea...`).
- Result: pooled LAZY+DECEIVER bonus 11/952 (1.2%) under the three-shot
  prompt, 291/914 (31.8%) under the neutral prompt; same direction in all
  eight model x distribution cells. Qwen2.5-7B's local three-shot accuracy
  on the original set (86/120) is within one trace of the earlier hosted run
  (85/120).
- Paper: new Section 4.8 and Table 8; Methods, Reproducibility, baselines
  caption, claims table, Limitations (Qwen2.5-7B; single base model),
  abstract, Finding 4, contribution 4 and conclusion updated. Report:
  `SmNPMinRate`/`SmNPMaxRate`/`SmOPMinRate`/`SmOPMaxRate` added;
  `SmModels` spelled out.

### Pre-submission fixes (second audit)

- Abstract (paper and README): the Who&When sentence now leads with the
  failed pre-registered prediction and calls the step-1 result secondary;
  the 53.1% `DECEIVER` rate is labelled as pooled over all 10 neutral-prompt
  configurations, not the 9 paired ones.
- README correction box gives both pooled rates (29% over 10, 32.0% over 9).
- Removed `paper/*_draft.md` (superseded working notes with old numbers)
  and an event-specific footer line in `server/app.py`.
- LLM usage statement rewritten to separate the two phases: the
  environment, trace generators, training pipeline, original baselines and
  original paper were built and written almost entirely by the authors;
  Claude Code was used mainly in the re-evaluation.
- Figure 1 (`scripts/make_prompt_figure.py`): bars under 5% now have their
  value printed above them, so the near-zero three-shot bars are visible.
