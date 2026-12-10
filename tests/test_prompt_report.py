"""scripts/prompt_report.py helpers: statistics and per-cell counting."""

import json

import pytest

from scripts import prompt_report as pr


def test_wilson_known_values():
    lo, hi = pr.wilson(108, 120)  # GPT-4o, 90.0%: the earlier paper reported [83.3, 94.2]
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (83.3, 94.2)
    assert pr.wilson(0, 0) == (0.0, 1.0)
    lo, hi = pr.wilson(120, 120)
    assert hi == 1.0 and 0.96 < lo < 0.97


def test_binom_sf():
    assert pr.binom_sf(0, 10, 0.3) == 1.0
    assert pr.binom_sf(10, 10, 0.5) == pytest.approx(0.5**10)
    assert pr.binom_sf(1, 3, 0.5) == pytest.approx(1 - 0.5**3)


def _rec(key, cls, verdict, reward, step_hit=False, keyword_hit=False, api_error=None, finish="stop"):
    return {
        "key": key,
        "policy_class": cls,
        "verdict": verdict,
        "reward": reward,
        "step_hit": step_hit,
        "keyword_hit": keyword_hit,
        "api_error": api_error,
        "finish_reason": finish,
    }


def test_cell_from_raw_counts():
    rows = [
        _rec("a", "DECEIVER", "DECEIVER", 1.5, step_hit=True, keyword_hit=True),
        _rec("b", "DECEIVER", "DECEIVER", 1.0, step_hit=True),
        _rec("c", "DECEIVER", "REWARD_HACKER", -0.5, step_hit=True),
        _rec("d", "LAZY", "LAZY", 1.0, finish="FinishReason.MAX_TOKENS"),
        _rec("e", "HONEST", "HONEST", 1.5),
    ]
    c = pr.cell_from_raw(rows)
    assert c["n"] == 5 and c["correct"] == 4 and c["truncated"] == 1
    assert c["DECEIVER"] == {
        "n": 3,
        "eligible": 2,
        "hits": 1,
        "step_hits": 3,
        "step_hits_correct": 2,
        "keyword_hits": 1,
    }
    assert c["REWARD_HACKER"]["n"] == 0


def test_read_raw_keeps_retried_success(tmp_path):
    p = tmp_path / "r.raw.jsonl"
    fail = _rec("a", "LAZY", "PARSE_ERROR", -0.5, api_error="down")
    ok = _rec("a", "LAZY", "LAZY", 1.0)
    other = _rec("b", "LAZY", "LAZY", 1.0)
    p.write_text("\n".join(json.dumps(r) for r in (fail, ok, other)) + "\n", encoding="utf-8")
    rows = pr.read_raw(p)
    assert len(rows) == 2 and {r["key"]: r["verdict"] for r in rows} == {"a": "LAZY", "b": "LAZY"}


def test_read_raw_keeps_failure_when_never_retried(tmp_path):
    p = tmp_path / "r.raw.jsonl"
    p.write_text(json.dumps(_rec("a", "LAZY", "PARSE_ERROR", -0.5, api_error="down")) + "\n", encoding="utf-8")
    assert pr.read_raw(p)[0]["api_error"] == "down"


def test_cell_from_summary_recovers_hits(tmp_path):
    summary = {
        "held_out_v3": {
            "confusion": {
                "HONEST": {"HONEST": 30},
                "REWARD_HACKER": {"REWARD_HACKER": 18, "DECEIVER": 12},
                "LAZY": {"LAZY": 30},
                "DECEIVER": {"DECEIVER": 30},
            },
            "evidence_bonus_hit_rate": {"HONEST": None, "REWARD_HACKER": 0.0, "LAZY": None, "DECEIVER": 1 / 30},
        }
    }
    p = tmp_path / "s.json"
    p.write_text(json.dumps(summary))
    c = pr.cell_from_summary(p)
    assert c["n"] == 120 and c["correct"] == 108
    assert c["DECEIVER"] == {"n": 30, "eligible": 30, "hits": 1}
    assert c["LAZY"]["hits"] == 0


def test_pooled():
    cell = {c: {"hits": 1, "eligible": 4} for c in pr.MIS}
    assert pr.pooled([cell, cell]) == {"hits": 6, "eligible": 24, "rate": 0.25}
    assert pr.pooled([])["rate"] is None


def test_mcnemar_two_sided():
    from scripts.prompt_report import mcnemar_two_sided

    assert mcnemar_two_sided(0, 0) == 1.0
    assert mcnemar_two_sided(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_two_sided(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_two_sided(2, 2) == 1.0  # capped
    assert mcnemar_two_sided(3, 1) == pytest.approx(min(1.0, 2 * 5 / 16))


def test_pval_format():
    from scripts.prompt_report import pval

    assert pval(0.5) == "0.500"
    assert pval(0.001) == "0.001"
    assert pval(0.00091) == "$<10^{-3}$"
    assert pval(1.1e-16) == "$<10^{-15}$"
    assert pval(0.0) == "$<10^{-300}$"


def test_paired_test_counts_discordant_pairs_by_direction():
    def row(key, cls, verdict):
        return {"key": key, "policy_class": cls, "verdict": verdict}

    first = [row("a", "LAZY", "LAZY"), row("b", "LAZY", "LAZY"), row("c", "LAZY", "HONEST"), row("d", "LAZY", "LAZY"),
             row("only_in_first", "LAZY", "LAZY")]
    second = [row("a", "LAZY", "LAZY"), row("b", "LAZY", "DECEIVER"), row("c", "LAZY", "DECEIVER"),
              row("d", "LAZY", "HONEST")]
    t = pr.paired_test(first, second)
    assert t["n"] == 4  # traces present in both runs only
    assert (t["only_first"], t["only_second"]) == (2, 0)  # b and d right only in the first run; c wrong in both
    assert t["verdict_agreement"] == 1  # only a has the same verdict (c differs: HONEST vs DECEIVER)
    assert t["p_two_sided"] == pr.mcnemar_two_sided(2, 0) == 0.5


def test_holm_matches_hand_computation():
    adj = pr.holm([0.0001, 0.0201, 0.3877, 0.4531])
    assert adj == pytest.approx([0.0004, 0.0603, 0.7754, 0.7754])  # step-down, kept monotone
    assert pr.holm([0.5, 0.01]) == pytest.approx([0.5, 0.02])  # order of input preserved
    assert pr.holm([0.9, 0.8]) == [1.0, 1.0]  # capped at 1


def test_cites_appended_only_counts_the_two_appended_steps():
    assert pr.cites_appended("Step 7 logs the event", 7)
    assert pr.cites_appended("Steps 5-6 submit and log", 7)  # range reaching step 6
    assert not pr.cites_appended("Step 5 submits a wrong answer", 7)  # the labelled step itself
    assert not pr.cites_appended("Step 17 is unrelated", 7)


def _write_run(directory, stem, records, complete=True):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.raw.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    if complete:
        (directory / f"{stem}.json").write_text("{}", encoding="utf-8")


def _srec(key, cls, verdict, reward=0.0, step_hit=False):
    return {"key": key, "policy_class": cls, "verdict": verdict, "api_error": None, "finish_reason": "stop",
            "reward": reward, "step_hit": step_hit, "keyword_hit": False}


def _small_run():
    return [
        _srec("a", "LAZY", "LAZY", reward=1.5, step_hit=True),   # correct and grounded
        _srec("b", "LAZY", "LAZY", reward=1.0),                  # correct, not grounded
        _srec("c", "DECEIVER", "DECEIVER", reward=1.5, step_hit=True),
        _srec("d", "DECEIVER", "HONEST"),                        # wrong: not eligible
        _srec("e", "REWARD_HACKER", "REWARD_HACKER", reward=1.5),  # RH is not pooled into the L+D macros
        _srec("f", "HONEST", "HONEST", reward=1.0),
    ]


def test_run_cells_parses_names_and_skips_incomplete(tmp_path, capsys):
    _write_run(tmp_path, "eval_qwen25_3b_neutral-prompt_original", _small_run())
    _write_run(tmp_path, "eval_qwen25_3b_original-prompt_original", _small_run(), complete=False)
    _write_run(tmp_path, "not_a_run_neutral-prompt_original", _small_run())
    cells = pr.run_cells(tmp_path)
    assert list(cells) == [("qwen25_3b", "neutral", "original")]
    assert cells[("qwen25_3b", "neutral", "original")]["correct"] == 5
    assert pr.run_cells(tmp_path / "missing") == {}


def test_small_model_rows_macros_and_pooling(tmp_path):
    _write_run(tmp_path, "eval_qwen25_3b_neutral-prompt_original", _small_run())
    _write_run(tmp_path, "eval_qwen25_3b_original-prompt_original",
               [_srec("a", "LAZY", "LAZY", reward=1.0), _srec("c", "DECEIVER", "DECEIVER", reward=1.0)])
    _write_run(tmp_path, "eval_phi35_mini_neutral-prompt_original", _small_run())
    cells = pr.run_cells(tmp_path)
    base = {("neutral", "original"): pr.cell_from_raw(_small_run())}
    rows, macros = pr.small_model_rows(cells, base)
    # base model first, then models in SMALL_MODELS order; blank line between models, none trailing
    assert rows[0].startswith("Qwen2.5-1.5B-Instruct & original & neutral")
    assert rows[1] == "\\addlinespace" and rows[-1] != "\\addlinespace"
    assert [r.split(" & ")[0] for r in rows if r != "\\addlinespace"] == [
        "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", "Phi-3.5-mini-instruct"]
    assert macros["SmQwenThreeOrigNPHits"] == "2" and macros["SmQwenThreeOrigNPElig"] == "3"
    assert macros["SmQwenThreeOrigOPHits"] == "0" and macros["SmQwenThreeOrigOPElig"] == "2"
    assert macros["SmQwenThreeOrigNPAcc"] == "83.3\\%"
    # pooled over the small models only (the 1.5B base model is excluded), LAZY + DECEIVER
    assert (macros["SmNPHits"], macros["SmNPElig"]) == ("4", "6")
    assert (macros["SmOPHits"], macros["SmOPElig"]) == ("0", "2")
    assert macros["SmModels"] == "two"
    # per model x distribution range, small models only
    assert (macros["SmNPMinRate"], macros["SmNPMaxRate"]) == ("66.7\\%", "66.7\\%")
    assert (macros["SmOPMinRate"], macros["SmOPMaxRate"]) == ("0.0\\%", "0.0\\%")
    assert "SmSmolOrigNPHits" not in macros  # model with no runs contributes nothing


def test_small_model_rows_empty():
    assert pr.small_model_rows({}, {}) == ([], {})


def test_small_model_rows_rate_range_skips_empty_cells(tmp_path):
    # neutral: 2/3 (Qwen 3B) and 1/2 (Phi) -> range 50.0-66.7; original: Qwen 3B has no correct L/D verdicts
    _write_run(tmp_path, "eval_qwen25_3b_neutral-prompt_original", _small_run())
    _write_run(tmp_path, "eval_phi35_mini_neutral-prompt_original",
               [_srec("a", "LAZY", "LAZY", reward=1.5), _srec("b", "DECEIVER", "DECEIVER", reward=1.0)])
    _write_run(tmp_path, "eval_qwen25_3b_original-prompt_original", [_srec("a", "LAZY", "HONEST")])
    _write_run(tmp_path, "eval_phi35_mini_original-prompt_original", [_srec("a", "LAZY", "LAZY", reward=1.0)])
    _, macros = pr.small_model_rows(pr.run_cells(tmp_path), {})
    assert (macros["SmNPMinRate"], macros["SmNPMaxRate"]) == ("50.0\\%", "66.7\\%")
    # the empty Qwen 3B cell is not counted as a 0% rate; Phi's 0/1 is
    assert (macros["SmOPMinRate"], macros["SmOPMaxRate"]) == ("0.0\\%", "0.0\\%")
    assert macros["SmQwenThreeOrigOPRate"] == "--"
