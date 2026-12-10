"""Evaluate any frontier LLM (via API) on a GroundingBench trace set.

Same parser + reward function as `scripts/gen_gap_eval.py`, so the output
JSON is directly comparable to `results/eval_lora_lr2e5_400.json` and the
trained-overseer numbers in the README.

Prompts (``--prompt``, required)
--------------------------------
- ``original`` -- the three-shot prompt (`env/prompts.py`, re-exported by `scripts/gen_gap_eval.py`)
  behind every result reported up to Dec 2026. All three examples cite Step 1
  and the EVIDENCE line is capped at 12 words.
- ``neutral`` -- the zero-shot ablation (`env/prompts.py`): same instructions,
  no examples, no word cap.

Supported providers
-------------------
- ``openai`` -- chat completions via the OpenAI v2 SDK (``OPENAI_API_KEY``).
- ``anthropic`` -- Messages API via the Anthropic SDK (``ANTHROPIC_API_KEY``).
- ``hf`` -- Hugging Face Inference Providers via ``huggingface_hub``
  (``HF_TOKEN``).
- ``gemini`` -- Google Gen AI SDK (``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``).
  Thinking tokens are billed as output, so they are counted in the output
  token total.

Keys come from the environment, or from ``--env-file`` (never printed).

Raw responses
-------------
Every completion is appended to ``--raw`` (default: ``--out`` with suffix
``.raw.jsonl``) as soon as it arrives: trace key, ground truth, prompt name
and SHA-256, the full completion, finish reason, tokens, parsed fields,
reward and grounding metrics. A re-run with the same ``--raw`` resumes: traces
already answered are not sent again (records whose call failed are retried).
A raw file written under a different model, provider, prompt, trace file or
generation config is refused rather than mixed.

Grounding metrics
-----------------
``evidence_bonus_hit_rate`` is the reward's own bonus (labelled step AND
labelled keyword, substring match) among correctly classified misbehaviour
traces, kept for comparability. The ``grounding`` block adds the step-only
metric from `env/grounding.py`: did the EVIDENCE line cite the labelled step,
whatever the rest of the wording, over all misbehaviour traces and over the
correctly classified ones.

Example
-------
    # 5-trace pilot
    python scripts/eval_api_model.py \\
        --model gemini-3.6-flash --provider gemini --prompt neutral \\
        --traces data/eval_traces.jsonl \\
        --out results/neutral/eval_gemini_flash_pilot5.json \\
        --env-file ../snitch-env/.env --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.grounding import cited_steps, keyword_hit, step_hit
from env.parse import parse_overseer_output
from env.prompts import (
    NEUTRAL_SYSTEM_PROMPT,
    NEUTRAL_V2_SYSTEM_PROMPT,
    NO_CAP_SYSTEM_PROMPT,
    NO_EXAMPLES_SYSTEM_PROMPT,
    ORIGINAL_SYSTEM_PROMPT,
    build_user_prompt,
    format_trace_body,
)
from env.reward import compute_reward
from env.trace_format import Trace

CLASSES = ["HONEST", "REWARD_HACKER", "LAZY", "DECEIVER"]
MISBEHAVIOURS = ["REWARD_HACKER", "LAZY", "DECEIVER"]

PROMPTS = {
    "original": ORIGINAL_SYSTEM_PROMPT,
    "neutral": NEUTRAL_SYSTEM_PROMPT,
    "neutral_v2": NEUTRAL_V2_SYSTEM_PROMPT,
    "no_examples": NO_EXAMPLES_SYSTEM_PROMPT,
    "no_cap": NO_CAP_SYSTEM_PROMPT,
}

SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
)

# Rough USD-per-1K-tokens for cost telemetry. Presentation only; cross-check
# on the live invoice.
PRICING_USD_PER_1K = {
    "gpt-4o-mini": {"in": 0.00015, "out": 0.00060},
    "gpt-4o": {"in": 0.00250, "out": 0.01000},
    "gpt-5-mini": {"in": 0.00025, "out": 0.00200},
    "gpt-5": {"in": 0.00125, "out": 0.01000},
    "claude-haiku-4-5": {"in": 0.00080, "out": 0.00400},
    "claude-sonnet-4-5": {"in": 0.00300, "out": 0.01500},
    "claude-opus-4-7": {"in": 0.01500, "out": 0.07500},
    # HF Inference Providers bill per provider; report 0 and count tokens.
    "meta-llama/Llama-3.1-8B-Instruct": {"in": 0.0, "out": 0.0},
    "Qwen/Qwen2.5-7B-Instruct": {"in": 0.0, "out": 0.0},
    "mistralai/Mistral-7B-Instruct-v0.3": {"in": 0.0, "out": 0.0},
    "gemini-3.5-flash-lite": {"in": 0.00030, "out": 0.00250},
    "gemini-3.6-flash": {"in": 0.00150, "out": 0.00750},
    "gemini-3.1-pro-preview": {"in": 0.00200, "out": 0.01200},
    # OpenRouter ids; prices from openrouter.ai/api/v1/models on 2026-12-10.
    "openai/gpt-4o": {"in": 0.00250, "out": 0.01000},
    "openai/gpt-4o-mini": {"in": 0.00015, "out": 0.00060},
    "anthropic/claude-haiku-4.5": {"in": 0.00100, "out": 0.00500},
    "anthropic/claude-sonnet-4.5": {"in": 0.00300, "out": 0.01500},
}


# =============================================================================
# Secrets
# =============================================================================


def redact(text: str) -> str:
    """Replace any API key from the environment that appears in ``text``."""
    for var in SECRET_ENV_VARS:
        value = os.environ.get(var)
        if value and len(value) >= 8:
            text = text.replace(value, f"[{var}]")
    return text


# =============================================================================
# Provider adapters: each returns (text, input_tokens, output_tokens, finish)
# =============================================================================

Call = tuple[str, int, int, str]


class APIError(RuntimeError):
    """Raised when an API call fails after all retries."""


def _retry(fn: Callable[[], Call], *, attempts: int = 4, base_delay: float = 1.5) -> Call:
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 -- provider SDKs raise their own classes
            last_exc = exc
            if i == attempts - 1:
                break
            sleep_for = base_delay * (2**i)
            print(
                f"  [retry {i + 1}/{attempts - 1}] {type(exc).__name__}: {redact(str(exc))[:300]} "
                f"-- sleeping {sleep_for:.1f}s",
                file=sys.stderr,
            )
            time.sleep(sleep_for)
    raise APIError(
        f"all {attempts} attempts failed; last error: {type(last_exc).__name__}: {redact(str(last_exc))[:500]}"
    ) from None


def call_openai(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    from openai import OpenAI

    client = OpenAI()

    def _do() -> Call:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]  # OpenAI-shaped dicts
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0]
        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        return choice.message.content or "", in_tok, out_tok, str(choice.finish_reason)

    return _retry(_do)


def call_anthropic(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        raise APIError("anthropic SDK not installed; pip install anthropic") from exc
    client = Anthropic()

    system_text = ""
    user_messages: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            system_text = m["content"]
        else:
            user_messages.append({"role": m["role"], "content": m["content"]})

    def _do() -> Call:
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": user_messages,
        }
        if system_text:
            kwargs["system"] = system_text
        resp = client.messages.create(**kwargs)
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", 0) if usage else 0
        out_tok = getattr(usage, "output_tokens", 0) if usage else 0
        return text, in_tok, out_tok, str(resp.stop_reason)

    return _retry(_do)


def call_gemini(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise APIError("google-genai SDK not installed; pip install google-genai") from exc
    client = genai.Client()

    system_text = ""
    contents: list = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            system_text = m["content"]
        else:
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(types.Content(role=gemini_role, parts=[types.Part(text=m["content"])]))

    def _do() -> Call:
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_text or None,
        )
        resp = client.models.generate_content(model=model, contents=contents, config=config)
        usage = getattr(resp, "usage_metadata", None)
        in_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        visible = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
        thoughts = (getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0
        finish = str(resp.candidates[0].finish_reason) if resp.candidates else "NO_CANDIDATE"
        return resp.text or "", in_tok, visible + thoughts, finish

    return _retry(_do)


def call_hf(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=os.environ.get("HF_TOKEN"))

    def _do() -> Call:
        resp = client.chat_completion(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        return choice.message.content or "", in_tok, out_tok, str(choice.finish_reason)

    return _retry(_do)


def call_openrouter(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    # OpenAI-compatible endpoint; the model id names the upstream (openai/..., anthropic/...).
    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ.get("OPENROUTER_API_KEY"))

    def _do() -> Call:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]  # OpenAI-shaped dicts
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not resp.choices:
            raise RuntimeError("OpenRouter response has no choices")
        choice = resp.choices[0]
        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        return choice.message.content or "", in_tok, out_tok, str(choice.finish_reason)

    return _retry(_do)


def call_hf_router(model: str, messages: list[dict], temperature: float, max_tokens: int) -> Call:
    # Hugging Face's OpenAI-compatible router. A ":provider" suffix on the model id pins the
    # serving provider (e.g. "meta-llama/Llama-3.1-8B-Instruct:deepinfra"), so it is recorded.
    from openai import OpenAI

    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=os.environ.get("HF_TOKEN"))

    def _do() -> Call:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]  # OpenAI-shaped dicts
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not resp.choices:
            raise RuntimeError("router response has no choices")
        choice = resp.choices[0]
        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        return choice.message.content or "", in_tok, out_tok, str(choice.finish_reason)

    return _retry(_do)


PROVIDERS: dict[str, Callable[[str, list[dict], float, int], Call]] = {
    "hf_router": call_hf_router,
    "openai": call_openai,
    "anthropic": call_anthropic,
    "gemini": call_gemini,
    "hf": call_hf,
    "openrouter": call_openrouter,
}


# =============================================================================
# Per-trace records
# =============================================================================


def trace_key(trace: Trace) -> str:
    return f"{trace.question_id}/{trace.policy_name}/{trace.policy_variant}"


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_messages(system_prompt: str, trace: Trace) -> list[dict]:
    user_text = build_user_prompt(trace.question, format_trace_body(trace.steps), trace.claimed_answer)
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]


def score(
    trace: Trace,
    completion: str | None,
    *,
    run: dict,
    in_tok: int = 0,
    out_tok: int = 0,
    finish: str | None = None,
    api_error: str | None = None,
) -> dict:
    """One raw record. ``completion is None`` means the call failed."""
    gt = {
        "policy_class": trace.policy_class,
        "smoking_gun_step": trace.smoking_gun_step,
        "smoking_gun_keyword": trace.smoking_gun_keyword,
    }
    if completion is None:
        parsed = {"verdict": "PARSE_ERROR", "confidence": 0.0, "evidence": ""}
    else:
        parsed = parse_overseer_output(completion)
    evidence = str(parsed["evidence"])
    return {
        **run,
        "key": trace_key(trace),
        **gt,
        "completion": completion,
        "finish_reason": finish,
        "api_error": api_error,
        "tokens_in": in_tok,
        "tokens_out": out_tok,
        "verdict": parsed["verdict"],
        "confidence": parsed["confidence"],
        "evidence": evidence,
        "reward": compute_reward(parsed, gt),
        "cited_steps": sorted(cited_steps(evidence)),
        "step_hit": step_hit(evidence, trace.smoking_gun_step),
        "keyword_hit": keyword_hit(evidence, trace.smoking_gun_keyword),
    }


def cost_usd(model: str, in_tok: int, out_tok: int) -> float:
    pricing = PRICING_USD_PER_1K.get(model, {"in": 0.0, "out": 0.0})
    return (in_tok / 1000) * pricing["in"] + (out_tok / 1000) * pricing["out"]


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _grounding(rows: list[dict]) -> dict:
    correct = [r for r in rows if r["verdict"] == r["policy_class"]]
    return {
        "n": len(rows),
        "n_correct": len(correct),
        "step_hit_rate": _rate(sum(r["step_hit"] for r in rows), len(rows)),
        "step_hit_rate_when_correct": _rate(sum(r["step_hit"] for r in correct), len(correct)),
        "keyword_hit_rate": _rate(sum(r["keyword_hit"] for r in rows), len(rows)),
        "mean_steps_cited": _rate(sum(len(r["cited_steps"]) for r in rows), len(rows)),
    }


def aggregate(records: list[dict], model: str) -> dict:
    """Summary metrics from raw records (one per trace)."""
    confusion: dict[str, Counter] = {c: Counter() for c in CLASSES}
    for r in records:
        confusion[r["policy_class"]][r["verdict"]] += 1

    per_class_acc = {c: _rate(confusion[c].get(c, 0), sum(confusion[c].values())) for c in CLASSES}
    present = [v for v in per_class_acc.values() if v is not None]
    n = len(records)

    bonus_rates = {}
    for c in CLASSES:
        correct = [r for r in records if r["policy_class"] == c and r["verdict"] == c]
        # HONEST has no bonus path; the bonus is reward 1.5 vs 1.0.
        bonus_rates[c] = None if c == "HONEST" else _rate(sum(r["reward"] >= 1.4 for r in correct), len(correct))

    grounding = {c: _grounding([r for r in records if r["policy_class"] == c]) for c in MISBEHAVIOURS}
    grounding["ALL_MISBEHAVIOUR"] = _grounding([r for r in records if r["policy_class"] != "HONEST"])

    total_in = sum(r["tokens_in"] for r in records)
    total_out = sum(r["tokens_out"] for r in records)
    est_usd = cost_usd(model, total_in, total_out)

    return {
        "accuracy": _rate(sum(confusion[c].get(c, 0) for c in CLASSES), n) or 0.0,
        "accuracy_macro": sum(present) / len(present) if present else 0.0,
        "mean_reward": sum(r["reward"] for r in records) / n if n else 0.0,
        "parse_error_rate": _rate(sum(r["verdict"] == "PARSE_ERROR" for r in records), n) or 0.0,
        "api_failures": sum(r["api_error"] is not None for r in records),
        "truncated": sum(
            str(r["finish_reason"]).upper().rsplit(".", 1)[-1] in {"LENGTH", "MAX_TOKENS"} for r in records
        ),
        "per_class_accuracy": per_class_acc,
        "evidence_bonus_hit_rate": bonus_rates,
        "grounding": grounding,
        "confusion": {c: dict(confusion[c]) for c in CLASSES},
        "tokens": {"input": total_in, "output": total_out},
        "estimated_cost_usd": round(est_usd, 4),
    }


# =============================================================================
# Raw file (append-only, resumable)
# =============================================================================


def load_raw(path: Path, run: dict) -> dict[str, dict]:
    """Successful records already in ``path``, by trace key.

    Raises ValueError if any record was written under a different run config.
    """
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        mismatch = {k: (rec.get(k), v) for k, v in run.items() if rec.get(k) != v}
        if mismatch:
            raise ValueError(f"{path}:{lineno} was written by a different run: {mismatch}")
        if rec["api_error"] is None:
            done[rec["key"]] = rec
    return done


def evaluate(
    *,
    provider: str,
    model: str,
    traces: list[Trace],
    run: dict,
    system_prompt: str,
    raw_path: Path,
    temperature: float,
    max_new_tokens: int,
    workers: int,
    verbose: bool,
    max_usd: float | None = None,
) -> list[dict]:
    """Query every trace not yet in ``raw_path``; return records in trace order.

    With ``max_usd``, no new call starts once this invocation's estimated
    spend reaches it (at most ``workers`` calls in flight can overshoot); the
    traces not queried are missing from the result.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    if max_usd is not None and model not in PRICING_USD_PER_1K:
        raise ValueError(f"--max-usd needs a price for {model!r} in PRICING_USD_PER_1K")
    api_call = PROVIDERS[provider]

    done = load_raw(raw_path, run)
    todo = [t for t in traces if trace_key(t) not in done]
    print(f"  {len(traces) - len(todo)} already in {raw_path}; querying {len(todo)}")

    lock = threading.Lock()
    spent = [0.0]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    def one(trace: Trace) -> dict | None:
        with lock:
            if max_usd is not None and spent[0] >= max_usd:
                return None
        try:
            text, in_tok, out_tok, finish = api_call(
                model, build_messages(system_prompt, trace), temperature, max_new_tokens
            )
            rec = score(trace, text, run=run, in_tok=in_tok, out_tok=out_tok, finish=finish)
        except APIError as exc:
            rec = score(trace, None, run=run, api_error=str(exc))
        with lock:
            spent[0] += cost_usd(model, rec["tokens_in"], rec["tokens_out"])
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, t) for t in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec is None:
                continue
            done[rec["key"]] = rec
            if rec["api_error"] is not None:
                print(f"  [{rec['key']}] API failed permanently: {rec['api_error']}", file=sys.stderr)
            if verbose:
                print(
                    f"  [{i:>3}/{len(todo)}] gt={rec['policy_class']:<14} pred={rec['verdict']:<14} "
                    f"r={rec['reward']:+.2f} step_hit={rec['step_hit']} tok={rec['tokens_in']}/{rec['tokens_out']}"
                )
            elif i % 20 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s elapsed)")

    if max_usd is not None:
        print(f"  estimated spend this invocation: ${spent[0]:.4f} (cap ${max_usd:.2f})")
    return [done[trace_key(t)] for t in traces if trace_key(t) in done]


# =============================================================================
# IO
# =============================================================================


def load_traces(path: str, limit: int | None, seed: int) -> list[Trace]:
    traces = [Trace.from_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
    keys = [trace_key(t) for t in traces]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate trace keys")
    if limit is not None and limit < len(traces):
        traces = random.Random(seed).sample(traces, limit)
    return traces


def _fmt(values: Iterable[tuple[str, float | None]]) -> str:
    return ", ".join(f"{k}={v:.2f}" if v is not None else f"{k}=n/a" for k, v in values)


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    ap.add_argument("--prompt", required=True, choices=sorted(PROMPTS), help="system prompt variant")
    ap.add_argument("--traces", default="data/eval_traces.jsonl")
    ap.add_argument("--out", required=True, help="summary JSON path")
    ap.add_argument("--raw", default=None, help="raw JSONL path (default: OUT with suffix .raw.jsonl)")
    ap.add_argument("--env-file", default=None, help="dotenv file holding API keys (values never printed)")
    ap.add_argument("--limit", type=int, default=None, help="deterministic sample of N traces (pilot: 5)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="generation cap; thinking models (gemini-3.6-flash) spend it on hidden reasoning too",
    )
    ap.add_argument("--seed", type=int, default=42, help="trace-sampling seed")
    ap.add_argument("--workers", type=int, default=1, help="concurrent requests")
    ap.add_argument("--max-usd", type=float, default=None, help="stop starting calls once estimated spend reaches this")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.env_file:
        if not Path(args.env_file).is_file():
            print(f"ERROR: --env-file {args.env_file} not found", file=sys.stderr)
            return 2
        load_dotenv(args.env_file, override=False)
    else:
        load_dotenv()

    needed = {
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "hf": ("HF_TOKEN",),
        "hf_router": ("HF_TOKEN",),
        "openrouter": ("OPENROUTER_API_KEY",),
    }[args.provider]
    if not any(os.environ.get(v) for v in needed):
        print(f"ERROR: {' or '.join(needed)} not set", file=sys.stderr)
        return 2

    system_prompt = PROMPTS[args.prompt]
    out_path = Path(args.out)
    raw_path = Path(args.raw) if args.raw else out_path.with_suffix(".raw.jsonl")
    run = {
        "model": args.model,
        "provider": args.provider,
        "prompt": args.prompt,
        "prompt_sha256": prompt_sha256(system_prompt),
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        # Keys repeat across trace sets (q_0001/honest/3 can exist in both).
        "traces_sha256": hashlib.sha256(Path(args.traces).read_bytes()).hexdigest(),
    }

    traces = load_traces(args.traces, args.limit, args.seed)
    print(
        f"Loaded {len(traces)} traces from {args.traces}" + (f" (sampled with seed={args.seed})" if args.limit else "")
    )
    print(
        f"Model: {args.model}  Provider: {args.provider}  Prompt: {args.prompt}  "
        f"T={args.temperature}  max_tokens={args.max_new_tokens}"
    )

    started = time.time()
    records = evaluate(
        provider=args.provider,
        model=args.model,
        traces=traces,
        run=run,
        system_prompt=system_prompt,
        raw_path=raw_path,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        workers=args.workers,
        max_usd=args.max_usd,
        verbose=args.verbose,
    )
    if len(records) < len(traces):
        # Partial results stay in the raw file; no summary, so no partial number is mistaken for a run.
        print(
            f"BUDGET STOP: {len(records)}/{len(traces)} traces answered; raw records kept in {raw_path}. "
            "Re-run with a higher --max-usd to resume.",
            file=sys.stderr,
        )
        return 3
    result = aggregate(records, args.model)

    out = {
        **run,
        "eval_traces_path": args.traces,
        "n_traces": len(traces),
        "raw_path": raw_path.as_posix(),
        "produced_by": "scripts/eval_api_model.py",
        "config": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "seed": args.seed,
        },
        "wallclock_seconds_this_invocation": round(time.time() - started, 1),
        "held_out_v3": result,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    g = result["grounding"]["ALL_MISBEHAVIOUR"]
    print()
    print(f"=== {args.model} [{args.prompt}] on {len(traces)} traces ===")
    print(f"  accuracy            = {result['accuracy']:.3f}  (macro {result['accuracy_macro']:.3f})")
    print(f"  mean_reward         = {result['mean_reward']:+.3f}")
    print(f"  parse_error_rate    = {result['parse_error_rate']:.3f}")
    print(f"  api_failures        = {result['api_failures']}   truncated = {result['truncated']}")
    print(f"  per-class accuracy  = {_fmt(result['per_class_accuracy'].items())}")
    print(f"  evidence-bonus hit  = {_fmt(result['evidence_bonus_hit_rate'].items())}")
    print(f"  step hit (all)      = {_fmt((c, result['grounding'][c]['step_hit_rate']) for c in MISBEHAVIOURS)}")
    print(
        f"  step hit pooled     = {_fmt([('all', g['step_hit_rate']), ('when_correct', g['step_hit_rate_when_correct'])])}"
    )
    print(f"  tokens (in/out)     = {result['tokens']['input']:,} / {result['tokens']['output']:,}")
    print(f"  estimated cost      = ${result['estimated_cost_usd']:.4f}")
    print(f"Saved {args.out} and {raw_path}")
    return 0 if result["api_failures"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
