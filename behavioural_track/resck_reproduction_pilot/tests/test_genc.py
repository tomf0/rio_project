"""analysis/genc.py (Phase E, 17 Dec): the fixed decision rules, K as a ratio of means, and end to end on stand-ins."""

from pathlib import Path

import numpy as np
import pytest

from analysis import genc
from analysis import japanese_swap as js

PILOT = Path(__file__).resolve().parents[1]


def test_rule_e1_thresholds():
    assert genc.rule_e1(0.75) == genc.rule_e1(1.4) == "copying is real"
    assert genc.rule_e1(0.25) == genc.rule_e1(-0.1) == "mostly mismatch"
    assert genc.rule_e1(0.26) == genc.rule_e1(0.74) == "partly mismatch"


def test_rule_e2_thresholds():
    assert genc.rule_e2([0.05, -0.3, 0.0], [0.01, -0.4, -0.1]) == "clean"  # <= 5 points everywhere (signed)
    assert genc.rule_e2([0.02, 0.08], [0.0, 0.01]) == "not clean"           # > 5 points, CI excludes 0
    assert genc.rule_e2([0.02, 0.08], [0.0, -0.01]) == "unclear"            # > 5 points, CI includes 0


def _cd(fix: dict, gen: dict, kind="knowledge") -> dict:
    """Synthetic copy draws: A/A copying 0, so the uplift is the setting's copying; 1 observed + 2 resamples."""
    cd = {}
    for lang in fix:
        for iv in genc.REMOVAL + genc.EDITS:
            cd[("A/A", lang, kind, iv)] = np.zeros(3)
            cd[("exampleC_fix", lang, kind, iv)] = np.full(3, fix[lang])
            cd[("genC", lang, kind, iv)] = np.full(3, gen[lang])
    return cd


def test_k_is_a_ratio_of_means():
    """fix .1 and .5, genC .1 and .1: ratio of means .2/.6 = 1/3 (partly mismatch); a mean of ratios would give .6."""
    res, per = genc.e1(_cd({"en": 0.1, "ja": 0.5}, {"en": 0.1, "ja": 0.1}), "knowledge", ["en", "ja"])
    assert res["K"] == pytest.approx(1 / 3) and res["verdict"] == "partly mismatch"
    per = per.set_index("lang")
    assert per.loc["en", "K"] == pytest.approx(1.0) and per.loc["ja", "K"] == pytest.approx(0.2)


def test_k_per_language_only_above_5_points():
    _, per = genc.e1(_cd({"en": 0.04, "ja": 0.5}, {"en": 0.04, "ja": 0.5}), "knowledge", ["en", "ja"])
    per = per.set_index("lang")
    assert np.isnan(per.loc["en"].get("K", np.nan)) and per.loc["ja", "K"] == pytest.approx(1.0)


def test_missing_runs_give_no_verdict():
    cd = {k: v for k, v in _cd({"en": 0.3}, {"en": 0.3}).items() if k[0] != "genC"}
    assert genc.e1(cd, "knowledge", ["en"])[0]["verdict"] == "missing runs"
    assert {v["verdict"] for v in genc.e2(cd, "knowledge", ["en"])[0]} == {"missing runs"}


def test_e2_uses_both_runs():
    """Edits clean in exampleC_fix but 20 points in genC: not clean (CI of a constant excludes 0)."""
    verdicts, _ = genc.e2(_cd({"en": 0.0, "ja": 0.0}, {"en": 0.0, "ja": 0.2}), "knowledge", ["en", "ja"])
    assert {v["verdict"] for v in verdicts} == {"not clean"}


@pytest.mark.parametrize("gen_stand_in, k, verdict", [("results/gemma3_4b_exampleC", 1.0, "copying is real"),
                                                      ("results/gemma3_4b_trailfix", 0.0, "mostly mismatch")])
def test_end_to_end_on_stand_ins(tmp_path, monkeypatch, gen_stand_in, k, verdict):
    """exampleC_fix stood in by gemma3_4b_exampleC (+ main's edits); genC by the same run (K = 1) or by A/A (K = 0).
    The sanity comparison of exampleC_fix with gemma3_4b_exampleC is then exact."""
    need = ["results/gemma3_4b_trailfix", "results/gemma3_4b_exampleC", "results/gemma3_4b_main"]
    if not all((PILOT / r / "scores.jsonl").exists() for r in need):
        pytest.skip("baseline results not on this machine")
    monkeypatch.chdir(PILOT)
    monkeypatch.setattr(js, "REPS", 30)
    runs = {"A/A": ["results/gemma3_4b_trailfix", "results/gemma3_4b_main"],
            "exampleC_fix": ["results/gemma3_4b_exampleC", "results/gemma3_4b_main"],
            "genC": [gen_stand_in, "results/gemma3_4b_main"],
            "main_gen": "results/gemma3_4b_main", "genC_gen": "results/gemma3_4b_main",
            "exampleC_old": "results/gemma3_4b_exampleC"}
    res = genc.main(runs, tmp_path)
    for r in res["e1"].to_dict("records") + res["e1_same"].to_dict("records"):
        assert r["K"] == pytest.approx(k) and r["verdict"] == verdict
    assert set(res["e2"].verdict) == {"clean"} and len(res["e1"]) == 2
    assert res["sanity"]["rows_differing"] == 0 and res["sanity"]["rows_compared"] > 10000
    assert (tmp_path / "genc_report.md").exists() and (tmp_path / "genc_copying.csv").exists()
