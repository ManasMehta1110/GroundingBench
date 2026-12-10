"""Score a local model (base Qwen2.5-1.5B-Instruct or a GRPO LoRA checkpoint)
with the same prompts, parser, reward, raw-record format and summary as
`scripts/eval_api_model.py`.

Generation mirrors `scripts/gen_gap_eval.generate_verdict` (the code behind
every trained-overseer number in the paper): the tokenizer's chat template,
inputs truncated to 2,048 tokens, greedy decoding, 256 new tokens, bf16 on
GPU, one trace at a time. Only the system prompt changes with ``--prompt``.

Example
-------
    python scripts/eval_local_model.py --adapter ../snitch-env/checkpoints/original_seed1_lr2e5 \\
        --name original_seed1_lr2e5 --prompt neutral --traces data/eval_traces.jsonl \\
        --out results/neutral/eval_ckpt_original_seed1_lr2e5_original_n120.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_api_model as api

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_INPUT_TOKENS = 2048


def adapter_sha256(adapter: str | None) -> str | None:
    """SHA-256 of the adapter weights, so a raw file names the exact checkpoint."""
    if adapter is None:
        return None
    weights = Path(adapter) / "adapter_model.safetensors"
    return hashlib.sha256(weights.read_bytes()).hexdigest()


def make_local_call(model, tokenizer):  # type: ignore[no-untyped-def]
    """A provider function (same signature as eval_api_model's) backed by a local model."""
    import torch

    def call(_model_name: str, messages: list[dict], temperature: float, max_tokens: int) -> api.Call:
        if temperature != 0.0:
            raise api.APIError("local scoring is greedy only (temperature 0)")
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        new = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new, skip_special_tokens=True)
        hit_eos = len(new) > 0 and int(new[-1]) in {tokenizer.eos_token_id, tokenizer.pad_token_id}
        finish = "stop" if hit_eos or len(new) < max_tokens else "length"
        return text, int(inputs["input_ids"].shape[1]), len(new), finish

    return call


def generate_batch(model, tokenizer, batch: list[list[dict]], max_tokens: int) -> list[api.Call]:  # type: ignore[no-untyped-def]
    """Greedy generation for several prompts at once (left padding).

    Batched bf16 matmuls can break near-ties differently from batch size 1, so
    a batched run is recorded with its batch size and validated against an
    unbatched run before use (see REVISION_LOG.md).
    """
    import torch

    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
    tokenizer.padding_side = "left"
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_TOKENS)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    width = inputs["input_ids"].shape[1]
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    results: list[api.Call] = []
    for i in range(len(batch)):
        new = out[i][width:].tolist()
        n_new = len(new)
        for j, tok in enumerate(new):
            if tok in stops:
                n_new = j + 1  # count the stop token, as batch size 1 does
                break
        hit_stop = n_new > 0 and new[n_new - 1] in stops
        text = tokenizer.decode(new[:n_new], skip_special_tokens=True)
        finish = "stop" if hit_stop or n_new < max_tokens else "length"
        results.append((text, int(inputs["attention_mask"][i].sum()), n_new, finish))
    return results


def run_batched(model, tokenizer, traces, run, system_prompt, raw_path: Path, max_tokens: int, batch_size: int):  # type: ignore[no-untyped-def]
    """Same raw-record format and resume rules as eval_api_model.evaluate, batched."""
    done = api.load_raw(raw_path, run)
    todo = [t for t in traces if api.trace_key(t) not in done]
    # Similar lengths in a batch keep padding small.
    todo.sort(key=lambda t: len(api.build_messages(system_prompt, t)[1]["content"]))
    print(f"  {len(traces) - len(todo)} already in {raw_path}; generating {len(todo)} (batch {batch_size})")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        calls = generate_batch(model, tokenizer, [api.build_messages(system_prompt, t) for t in chunk], max_tokens)
        with raw_path.open("a", encoding="utf-8") as f:
            for t, (text, in_tok, out_tok, finish) in zip(chunk, calls, strict=True):
                rec = api.score(t, text, run=run, in_tok=in_tok, out_tok=out_tok, finish=finish)
                done[rec["key"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {min(start + batch_size, len(todo))}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    return [done[api.trace_key(t)] for t in traces]


def make_gguf_call(gguf: str, threads: int):  # type: ignore[no-untyped-def]
    """A provider function backed by llama.cpp on CPU (chat template from the GGUF metadata)."""
    from llama_cpp import Llama

    llm = Llama(model_path=gguf, n_ctx=4096, n_threads=threads, n_gpu_layers=0, seed=0, verbose=False)

    def call(_model_name: str, messages: list[dict], temperature: float, max_tokens: int) -> api.Call:
        if temperature != 0.0:
            raise api.APIError("local scoring is greedy only (temperature 0)")
        resp = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=max_tokens)  # type: ignore[arg-type]
        choice = resp["choices"][0]  # type: ignore[index]
        usage = resp["usage"]  # type: ignore[index]
        text = choice["message"]["content"] or ""
        return text, usage["prompt_tokens"], usage["completion_tokens"], str(choice["finish_reason"])

    return call


def load(adapter: str | None, base_model: str, dtype: str = "bfloat16", device_map: str = "cuda"):  # type: ignore[no-untyped-def]
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; the paper's numbers were produced in bf16 on GPU")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # bfloat16 on one GPU is what the paper's local runs used. float16 with device_map="auto"
    # exists for GPUs without fast bf16 (e.g. two T4s) and is recorded in the run when used.
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=getattr(torch, dtype), device_map=device_map)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)  # type: ignore[assignment]
    model.eval()
    return model, tokenizer


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint dir; omit for the base model")
    ap.add_argument("--gguf", default=None, help="score a GGUF model with llama.cpp on CPU instead")
    ap.add_argument("--threads", type=int, default=8, help="llama.cpp CPU threads (--gguf only)")
    ap.add_argument("--name", required=True, help="label stored as the run's model name")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--prompt", required=True, choices=sorted(api.PROMPTS))
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=1, help="1 = exactly as gen_gap_eval.py; >1 = batched")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--device-map", default="cuda", choices=["cuda", "auto"], help="auto: split across GPUs")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.gguf is not None and (args.adapter is not None or args.batch_size > 1):
        print("ERROR: --gguf takes no --adapter and no --batch-size", file=sys.stderr)
        return 2
    if args.adapter is not None and not (Path(args.adapter) / "adapter_config.json").is_file():
        print(f"ERROR: no adapter_config.json in {args.adapter}", file=sys.stderr)
        return 2

    system_prompt = api.PROMPTS[args.prompt]
    out_path = Path(args.out)
    raw_path = out_path.with_suffix(".raw.jsonl")
    run = {
        "model": args.name,
        "provider": "llamacpp" if args.gguf else "local",
        "prompt": args.prompt,
        "prompt_sha256": api.prompt_sha256(system_prompt),
        "temperature": 0.0,
        "max_new_tokens": args.max_new_tokens,
        "traces_sha256": hashlib.sha256(Path(args.traces).read_bytes()).hexdigest(),
        "base_model": Path(args.gguf).name if args.gguf else args.base_model,
        "adapter_sha256": adapter_sha256(args.adapter),
    }
    if args.batch_size > 1:
        run["batch_size"] = args.batch_size
    if args.dtype != "bfloat16":
        run["dtype"] = args.dtype
    traces = api.load_traces(args.traces, None, 42)
    print(f"{args.name} [{args.prompt}] on {len(traces)} traces from {args.traces}")

    if args.gguf:
        model = tokenizer = None
        api.PROVIDERS["local"] = make_gguf_call(args.gguf, args.threads)
    else:
        model, tokenizer = load(args.adapter, args.base_model, args.dtype, args.device_map)
        api.PROVIDERS["local"] = make_local_call(model, tokenizer)
    started = time.time()
    if args.batch_size > 1:
        records = run_batched(
            model, tokenizer, traces, run, system_prompt, raw_path, args.max_new_tokens, args.batch_size
        )
    else:
        records = api.evaluate(
            provider="local",
            model=args.name,
            traces=traces,
            run=run,
            system_prompt=system_prompt,
            raw_path=raw_path,
            temperature=0.0,
            max_new_tokens=args.max_new_tokens,
            workers=1,
            verbose=args.verbose,
        )
    result = api.aggregate(records, args.name)
    out = {
        **run,
        "adapter": None if args.adapter is None else Path(args.adapter).name,
        "eval_traces_path": args.traces,
        "n_traces": len(traces),
        "raw_path": raw_path.as_posix(),
        "produced_by": "scripts/eval_local_model.py",
        "device_map": args.device_map,
        "wallclock_seconds_this_invocation": round(time.time() - started, 1),
        "held_out_v3": result,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    bonus = result["evidence_bonus_hit_rate"]
    print(
        f"  acc={result['accuracy']:.3f} macro={result['accuracy_macro']:.3f} parse_err={result['parse_error_rate']:.3f} "
        f"truncated={result['truncated']} bonus RH/LAZY/DEC="
        + "/".join("n/a" if bonus[c] is None else f"{bonus[c]:.2f}" for c in api.MISBEHAVIOURS)
    )
    return 0 if result["api_failures"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
