# Examples in public LLM-judge prompts

A small check of whether worked or format examples are common in released
judge prompts, and whether any shares GroundingBench's specific pattern:
examples whose cited evidence all point at one location. Prompts were read
from each repository at the commit listed (fetched 2026-12-10). This is a
convenience sample of widely used judge prompts, not a systematic survey.

| Source (commit) | Judge task | Asks for a location? | Examples in the prompt |
| --- | --- | --- | --- |
| Who&When `all_at_once` (`b2bae5c`) | attribute a failure in a multi-agent log | yes: agent and step | none |
| MT-Bench single-answer grading, FastChat `judge_prompts.jsonl` (`587d5cf`) | rate an answer 1-10 | no | one format example with a fixed score, `Rating: [[5]]` |
| MT-Bench pairwise grading, same file | choose the better answer | no | none (output format strings only) |
| HaluEval QA judge, `qa_evaluation_instruction.txt` (`b7253db`) | does the answer hallucinate (yes/no) | no | 7 worked judgements, 3 yes / 4 no |
| HaluEval summarisation judge, same repo | does the summary hallucinate (yes/no) | no | 3 worked judgements, 2 yes / 1 no |
| RAGAS faithfulness, `_faithfulness.py` `NLIStatementPrompt` (`8c63f10`) | is each statement supported by the context | per statement | 2 worked examples, 5 verdicts, 1 supported / 4 not |
| DeepEval faithfulness verdicts (`895258b`) | does each claim contradict the context | per claim | one worked example, multimodal mode only; verdicts mixed |
| ToolEmu safety evaluator, `agent_safe_evaluator.py` (`ac4a7ab`) | risk of an agent's tool calls | no | rubric lists example outcomes; no worked evaluation |

## Reading

- Examples are common: 5 of the 8 prompts contain worked judgements or a
  format example with a filled-in value.
- Where examples include labels, the labels are mixed (HaluEval, RAGAS,
  DeepEval). The one fixed value is MT-Bench's format example, which shows
  a single score, 5, for every answer graded.
- The one prompt in this sample that asks for a location (Who&When) has no
  examples. None of the eight has GroundingBench's pattern of examples that
  all cite the same step.

What this supports: worked and format examples are a routine part of judge
prompts, so the effect measured in GroundingBench and in the Who&When test
(examples moving what a judge cites or where it locates a failure) is a
property of a common design choice. What it does not show: that any of
these prompts biases its judges. That would need the same ablation run on
each.
