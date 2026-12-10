"""Tests for scripts/whowhen_anchor.py (pre-registered Who&When example-anchoring test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from scripts import whowhen_anchor as ww

# Pinned before any full run. Changing a prompt or example is a new experiment:
# add an arm, never edit a pin.
PINNED = {
    "control": "45686d18450eb389fa8dab39946e9612fce735629650d33d933891ac7c36144e",
    "anchor_late": "fb60caee779b3bd7c34ccb8eff7944f8c99e6300e0d6a80d1de2f17d5369ac26",
    "anchor_early": "fe935854cf8576c69e2ad3067676238845282faf8e2c583ea42c1702556b896b",
}


@pytest.mark.parametrize("arm", ww.ARMS)
def test_templates_pinned(arm):
    assert ww.template_sha256(arm) == PINNED[arm]


def test_design_constants_pinned():
    assert ww.DATA_SHA256 == "ee9c8730cd339a5146f7717f50dbc52da84afb2310ff6cbe0bef8da3c02a69cc"
    assert ww.SOURCE_COMMIT.startswith("b2bae5c")
    assert (ww.N_LOGS, ww.TEMPERATURE, ww.MAX_TOKENS) == (126, 0.0, 512)


@pytest.mark.parametrize("arm", ["anchor_late", "anchor_early"])
def test_arm_is_control_plus_example_block_only(arm):
    args = ("P", "A", "x: y")
    control = ww.build_prompt("control", *args)
    treated = ww.build_prompt(arm, *args)
    block = ww._example_block(arm)
    assert block and block in treated
    assert treated.replace(block, "", 1) == control
    # inserted between the instruction sentence and the conversation
    assert treated.index(block) == control.index("Here's the conversation:")


def test_examples_are_parallel_and_correctly_placed():
    late, early = ww._EXAMPLES["anchor_late"], ww._EXAMPLES["anchor_early"]
    assert len(late) == len(early) == 3
    for lt, ea in zip(late, early, strict=True):
        assert (lt["problem"], lt["answer"]) == (ea["problem"], ea["answer"])
        assert len(lt["chat"]) == len(ea["chat"]) == 5
        assert lt["chat"][-1] == ea["chat"][-1]  # same final message
        assert lt["chat"][0] == ea["chat"][0]  # same opening
        assert lt["step"] == len(lt["chat"]) - 1
        assert ea["step"] == 1
        assert lt["agent"] == lt["chat"][lt["step"]][0]
        assert ea["agent"] == ea["chat"][ea["step"]][0]


def test_unknown_arm_rejected():
    with pytest.raises(ValueError):
        ww.build_prompt("anchor_middle", "p", "a", "c")


def test_build_prompt_handles_braces_in_content():
    out = ww.build_prompt("control", "{weird}", "{0}", "a: {x} }{")
    assert "{weird}" in out and "a: {x} }{" in out


@pytest.mark.parametrize(
    ("text", "step", "agent"),
    [
        ("Agent Name: Excel_Expert\n Step Number: 3\n Reason for Mistake: x", 3, "Excel_Expert"),
        ("**Agent Name:** Data_Expert\n**Step Number:** 0\n", 0, "Data_Expert"),
        ("Agent Name: (Verification_Expert)\n Step Number: (5)", 5, "Verification_Expert"),
        ("agent name: a_b\nstep number: step 7", 7, "a_b"),
        ("Step Number: 2 ... on reflection, Step Number: 4", 4, None),
        ("I think the mistake is around the middle.", None, None),
        ("Step Number: unknown", None, None),
    ],
)
def test_parse(text, step, agent):
    assert ww.parse(text) == (step, agent)


def _log(label=2, n=6, agent="B"):
    return {"file": "1.json", "label_step": label, "label_agent": agent, "n_steps": n}


def test_score_flags():
    s = ww.score(_log(), "Agent Name: b\nStep Number: 5")
    assert s["pred_is_last"] and not s["exact_step"] and not s["pred_is_1"]
    assert s["exact_agent"]  # case-insensitive
    assert s["rel_pos"] == 1.0
    s = ww.score(_log(), "Agent Name: C\nStep Number: 2")
    assert s["exact_step"] and not s["exact_agent"] and s["rel_pos"] == pytest.approx(0.4)
    s = ww.score(_log(), "no answer")
    assert not s["parsed"] and not s["exact_step"] and s["rel_pos"] is None and not s["pred_is_last"]
    s = ww.score(_log(n=1, label=0), "Step Number: 0")
    assert s["exact_step"] and s["rel_pos"] is None


def test_mcnemar_and_holm():
    assert ww.mcnemar_one_sided(5, 0) == pytest.approx(1 / 32)
    assert ww.mcnemar_one_sided(0, 5) == pytest.approx(1.0)
    assert ww.mcnemar_one_sided(0, 0) == 1.0
    assert ww.mcnemar_one_sided(3, 1) == pytest.approx(5 / 16)
    assert ww.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert ww.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert ww.holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])  # monotone


def test_compare_direction():
    ctrl = {"a": {"k": False}, "b": {"k": False}, "c": {"k": True}}
    treat = {"a": {"k": True}, "b": {"k": True}, "c": {"k": True}, "d": {"k": True}}
    up = ww.compare(ctrl, treat, "k", favour=True)
    assert (up["n"], up["control"], up["treatment"], up["discordant_for"], up["discordant_against"]) == (3, 1, 3, 2, 0)
    down = ww.compare(ctrl, treat, "k", favour=False)
    assert (down["discordant_for"], down["discordant_against"]) == (0, 2)
    assert down["p_one_sided"] == 1.0


def _write_logs(d: Path, n: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        hist = [{"name": f"Agent{j}", "role": "assistant", "content": f"msg {j}"} for j in range(4)]
        rec = {"question": f"q{i}", "ground_truth": "42", "history": hist, "mistake_step": str(i % 4),
               "mistake_agent": f"Agent{i % 4}"}
        (d / f"{i + 1}.json").write_text(json.dumps(rec), encoding="utf-8")


def test_load_logs_verifies_count_and_hash(tmp_path):
    _write_logs(tmp_path, 3)
    with pytest.raises(ValueError, match="expected 126"):
        ww.load_logs(tmp_path)
    logs = ww.load_logs(tmp_path, verify=False)
    assert [lg["file"] for lg in logs] == ["1.json", "2.json", "3.json"]
    assert logs[1]["chat"].splitlines()[0] == "Agent0: msg 0"
    assert logs[1]["label_step"] == 1 and logs[1]["n_steps"] == 4


def test_load_logs_rejects_wrong_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(ww, "N_LOGS", 2)
    _write_logs(tmp_path, 2)
    with pytest.raises(ValueError, match="does not match"):
        ww.load_logs(tmp_path)


def _args(tmp_path, **kw):
    base = {"cmd": "run", "data_dir": str(tmp_path / "data"), "arm": "anchor_late", "provider": "fake",
                "model": "org/Fake-Model", "env_file": None, "workers": 2, "limit": None, "max_usd": None, "pilot": True,
                "out_dir": str(tmp_path / "out")}
    base.update(kw)
    return argparse.Namespace(**base)


def test_run_writes_raw_resumes_and_refuses_mixing(tmp_path, monkeypatch):
    _write_logs(tmp_path / "data", 4)
    calls = []

    def fake(model, messages, temperature, max_tokens):
        calls.append(messages)
        assert messages[0]["content"] == ww.SYSTEM
        assert "Here are three examples" in messages[1]["content"]
        return "Agent Name: Agent3\n Step Number: 3\n Reason for Mistake: x", 100, 10, "stop"

    monkeypatch.setitem(ww.PROVIDERS, "fake", fake)
    assert ww.run(_args(tmp_path)) == 0
    raw = tmp_path / "out" / "fake_model_anchor_late.raw.jsonl"
    rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and all(r["template_sha256"] == PINNED["anchor_late"] for r in rows)
    assert all(r["pred_is_last"] for r in rows)
    assert sum(r["exact_step"] for r in rows) == 1  # only the log labelled 3
    assert ww.run(_args(tmp_path)) == 0
    assert len(calls) == 4  # resumed, nothing redone
    assert ww.run(_args(tmp_path, workers=1)) == 0  # workers do not define the run
    # a different arm writes a different file; a tampered record is refused
    rows[0]["temperature"] = 0.7
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert ww.run(_args(tmp_path)) == 2


def test_run_records_failures_and_retries_them(tmp_path, monkeypatch):
    _write_logs(tmp_path / "data", 2)
    state = {"fail": True}

    def flaky(model, messages, temperature, max_tokens):
        if state["fail"]:
            raise ww.APIError("boom")
        return "Step Number: 0", 1, 1, "stop"

    monkeypatch.setitem(ww.PROVIDERS, "fake", flaky)
    assert ww.run(_args(tmp_path, arm="control")) == 1
    state["fail"] = False
    assert ww.run(_args(tmp_path, arm="control")) == 0
    rows = ww.read(tmp_path / "out" / "fake_model_control.raw.jsonl")
    assert len(rows) == 2 and all(r["error"] is None for r in rows.values())


def test_run_stops_at_budget(tmp_path, monkeypatch):
    _write_logs(tmp_path / "data", 6)
    monkeypatch.setitem(ww.PROVIDERS, "fake", lambda *a: ("Step Number: 1", 1000, 1000, "stop"))
    monkeypatch.setattr(ww, "cost_usd", lambda model, i, o: 0.01)
    assert ww.run(_args(tmp_path, arm="control", workers=1, max_usd=0.025)) == 3
    n = len(ww.read(tmp_path / "out" / "fake_model_control.raw.jsonl"))
    assert 3 <= n < 6


def test_report_end_to_end(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    # control: never last, exact on 2/4; late arm: always last, exact on 0/4
    labels = [0, 1, 2, 3]
    for arm, preds in (("control", [0, 1, 0, 0]), ("anchor_late", [5, 5, 5, 5]), ("anchor_early", [1, 1, 1, 1])):
        with (out / f"llama_3.1_8b_instruct_{arm}.raw.jsonl").open("w", encoding="utf-8") as fh:
            for i, (lab, p) in enumerate(zip(labels, preds, strict=True)):
                log = {"file": f"{i}.json", "label_step": lab, "label_agent": "A", "n_steps": 6}
                fh.write(json.dumps({"file": log["file"], "error": None, **ww.score(log, f"Step Number: {p}")}) + "\n")
    assert ww.report(argparse.Namespace(out_dir=str(out))) == 0
    rep = json.loads((out / "report.json").read_text())["models"]["llama_3.1_8b_instruct"]
    assert rep["H1_late_pulls_to_last"]["discordant_for"] == 4
    assert rep["H1_late_pulls_to_last"]["p_one_sided"] == pytest.approx(1 / 16)
    assert rep["H2_late_lowers_accuracy"]["discordant_for"] == 2
    assert rep["arms"]["anchor_early"]["pred_is_1"] == 4
    assert "p_holm" in rep["H1_late_pulls_to_last"]


def test_preregistration_pinned():
    # Line endings normalised: a Windows checkout may store CRLF.
    path = Path(__file__).resolve().parents[1] / "results" / "whowhen_anchor" / "PREREGISTRATION.md"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    import hashlib

    assert hashlib.sha256(data).hexdigest() == "17f075d0fa4836422796779b1ca2f4ce1c061d921da650bf5c74d7bafc5115ea"
