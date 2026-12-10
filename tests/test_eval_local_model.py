"""scripts/eval_local_model.py batched decoding, with a fake model (no GPU, no weights)."""

import pytest

torch = pytest.importorskip("torch")

from scripts import eval_local_model as lm

EOS, PAD = 9, 8


class FakeTokenizer:
    eos_token_id = EOS
    pad_token_id = PAD
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[-1]["content"]

    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        assert self.padding_side == "left"
        ids = [[1] * len(t) for t in texts]
        width = max(map(len, ids))
        input_ids = [[PAD] * (width - len(x)) + x for x in ids]
        mask = [[0] * (width - len(x)) + [1] * len(x) for x in ids]
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(mask)}

    def decode(self, toks, skip_special_tokens):
        return "".join(
            "<s>" if t in (EOS, PAD) else str(t) for t in toks if not (skip_special_tokens and t in (EOS, PAD))
        )


class FakeModel:
    device = "cpu"

    def __init__(self, continuations):
        self.continuations = continuations

    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        rows = [list(r) + c[:max_new_tokens] for r, c in zip(input_ids.tolist(), self.continuations, strict=True)]
        width = max(map(len, rows))
        return torch.tensor([r + [PAD] * (width - len(r)) for r in rows])


def _msgs(text):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": text}]


def test_batch_strips_padding_and_counts_stop_token():
    model = FakeModel([[3, 4, EOS, PAD, PAD], [5, 6, 7, 2, EOS]])
    out = lm.generate_batch(model, FakeTokenizer(), [_msgs("ab"), _msgs("abcd")], max_tokens=10)
    assert out[0] == ("34", 2, 3, "stop")
    assert out[1] == ("5672", 4, 5, "stop")


def test_batch_marks_truncation():
    model = FakeModel([[3, 4, 5], [EOS]])
    out = lm.generate_batch(model, FakeTokenizer(), [_msgs("a"), _msgs("abc")], max_tokens=3)
    assert out[0] == ("345", 1, 3, "length")
    assert out[1] == ("", 3, 1, "stop")


def test_pad_as_stop_token_counts_once():
    model = FakeModel([[3, PAD, PAD], [4, 4, 4]])
    out = lm.generate_batch(model, FakeTokenizer(), [_msgs("a"), _msgs("a")], max_tokens=3)
    assert out[0] == ("3", 1, 2, "stop")
    assert out[1] == ("444", 1, 3, "length")


class _Captured(Exception):
    pass


def _capture_run(monkeypatch, tmp_path, extra):
    import sys

    from scripts import eval_local_model as elm

    seen = {}

    def fake_load(adapter, base_model, dtype="bfloat16", device_map="cuda"):
        seen["load"] = (dtype, device_map)
        return object(), object()

    def fake_batched(model, tokenizer, traces, run, *a, **k):
        seen["run"] = dict(run)
        raise _Captured

    monkeypatch.setattr(elm, "load", fake_load)
    monkeypatch.setattr(elm, "run_batched", fake_batched)
    argv = ["x", "--name", "m", "--prompt", "neutral", "--traces", "data/eval_traces.jsonl",
            "--out", str(tmp_path / "o.json"), "--batch-size", "4", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        elm.main()
    except _Captured:
        pass
    return seen


def test_default_precision_leaves_run_identity_unchanged(monkeypatch, tmp_path):
    seen = _capture_run(monkeypatch, tmp_path, [])
    assert seen["load"] == ("bfloat16", "cuda")
    assert "dtype" not in seen["run"]  # earlier runs (bf16) keep resuming


def test_float16_is_recorded_in_run(monkeypatch, tmp_path):
    seen = _capture_run(monkeypatch, tmp_path, ["--dtype", "float16", "--device-map", "auto"])
    assert seen["load"] == ("float16", "auto")
    assert seen["run"]["dtype"] == "float16"
