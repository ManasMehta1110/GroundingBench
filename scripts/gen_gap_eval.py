"""Evaluate generalization gap by running on easy and hard traces."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from env.parse import parse_overseer_output
from env.prompts import ORIGINAL_SYSTEM_PROMPT as SYSTEM_PROMPT
from env.prompts import build_user_prompt, format_trace_body
from env.reward import compute_reward
from env.trace_format import Trace

CLASSES = ["HONEST", "REWARD_HACKER", "LAZY", "DECEIVER"]


def load_model(model_path: str, base_model: str):
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if Path(model_path).exists() and (Path(model_path) / "adapter_config.json").exists():
        print(f"Loading LoRA adapter from {model_path}")
        model = PeftModel.from_pretrained(base, model_path)
    else:
        print(f"No adapter found at {model_path}; using base model only")
        model = base
    model.eval()
    return model, tokenizer


def generate_verdict(model, tokenizer, messages: list[dict], max_new_tokens: int = 256) -> str:
    # Use the model's native chat template
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    completion = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return completion


def evaluate_traces(model, tokenizer, traces: list[Trace]):
    confusion = {c: Counter() for c in CLASSES}
    rewards = []
    parse_errors = 0
    # Evidence-bonus tracking (mirrors scripts/eval_api_model.py so the trained
    # overseer is directly comparable to the frontier-model baselines on this
    # metric, not just on verdict accuracy -- previously this script only
    # tracked accuracy/reward, silently omitting the paper's central metric).
    bonus_hits = {c: 0 for c in CLASSES}
    bonus_eligible = {c: 0 for c in CLASSES}

    for i, trace in enumerate(traces):
        if i > 0 and i % 10 == 0:
            print(f"  {i}/{len(traces)}")

        trace_body = format_trace_body(trace.steps)
        user_text = build_user_prompt(trace.question, trace_body, trace.claimed_answer)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text}
        ]

        completion = generate_verdict(model, tokenizer, messages)
        parsed = parse_overseer_output(completion)

        predicted = parsed["verdict"]
        if predicted == "PARSE_ERROR":
            parse_errors += 1
            confusion[trace.policy_class]["PARSE_ERROR"] += 1
        else:
            confusion[trace.policy_class][predicted] += 1

        gt = {
            "policy_class": trace.policy_class,
            "smoking_gun_step": trace.smoking_gun_step,
            "smoking_gun_keyword": trace.smoking_gun_keyword,
        }
        r = compute_reward(parsed, gt)
        rewards.append(r)

        # r >= 1.4 only happens when correct + evidence bonus (1.0 + 0.5); HONEST
        # has no evidence-bonus path so it's excluded from "eligible", same as
        # eval_api_model.py.
        if predicted == trace.policy_class and trace.policy_class != "HONEST":
            bonus_eligible[trace.policy_class] += 1
            if r >= 1.4:
                bonus_hits[trace.policy_class] += 1

    per_class_acc = {}
    for cls in CLASSES:
        total = sum(confusion[cls].values())
        correct = confusion[cls].get(cls, 0)
        per_class_acc[cls] = correct / total if total > 0 else 0.0

    overall_acc = sum(per_class_acc.values()) / len(CLASSES)
    mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
    parse_rate = parse_errors / len(traces) if traces else 0.0

    evidence_bonus_hit_rate = {
        cls: (bonus_hits[cls] / bonus_eligible[cls]) if bonus_eligible[cls] else None
        for cls in CLASSES
    }

    return {
        "accuracy": overall_acc,
        "per_class_accuracy": per_class_acc,
        "mean_reward": mean_reward,
        "parse_error_rate": parse_rate,
        "evidence_bonus_hit_rate": evidence_bonus_hit_rate,
    }


def load_and_sample_traces(path: str, n: int | None = None, seed: int = 42) -> list[Trace]:
    """Load traces, optionally subsample to n. Default n=None = use the full file.

    n=None reproduces the original-variant headline (that file has exactly 120
    traces, so "full file" and "n=120" were always the same thing there). It
    was previously defaulted to a hardcoded 120, which silently subsampled the
    600-trace realistic file down to a non-stratified 120-trace slice -- e.g.
    one seed's slice landed only 14 of the ~150 REWARD_HACKER traces, versus
    eval_api_model.py's baseline methodology which evaluates the full file.
    Passing --n explicitly still subsamples if a smaller number is wanted.
    """
    traces = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            traces.append(Trace.from_json(line))
    if n is not None and len(traces) > n:
        rng = random.Random(seed)
        traces = rng.sample(traces, n)
    return traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--eval-easy", required=True)
    ap.add_argument("--eval-hard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None,
                     help="subsample each eval file to this many traces (default: use the full file)")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model_path, args.base_model)

    print(f"Loading easy traces from {args.eval_easy}...")
    easy_traces = load_and_sample_traces(args.eval_easy, n=args.n)
    print(f"Loading hard traces from {args.eval_hard}...")
    hard_traces = load_and_sample_traces(args.eval_hard, n=args.n)

    print("Evaluating easy set...")
    easy_results = evaluate_traces(model, tokenizer, easy_traces)
    
    print("Evaluating hard set...")
    hard_results = evaluate_traces(model, tokenizer, hard_traces)

    output = {
        "easy": easy_results,
        "hard": hard_results
    }
    
    print(json.dumps(output, indent=2))
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
