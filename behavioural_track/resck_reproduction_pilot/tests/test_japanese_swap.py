"""analysis/japanese_swap.py (Japanese copying test, 17 Dec): decision rule, paired bootstrap, end to end on stand-ins."""

from pathlib import Path

import numpy as np
import pytest

from analysis import japanese_swap as js

PILOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("r,expected", [((0.9, 0.6, 0.8), ("prompt", "wording")), ((0.9, 0.3, 0.5), ("mixed", "partly wording")),
                                        ((0.75, 0.5, 0.75), ("prompt", "wording")), ((0.25, 0.9, 0.25), ("habit", "not wording")),
                                        ((0.5, 0.5, 0.1), ("mixed", "not wording")), ((-0.1, 0.0, 1.2), ("habit", "wording"))])
def test_verdict(r, expected):
    assert js.verdict(*r) == expected


def test_pooled_bootstrap():
    ids = np.array(["a", "b", "c"])
    C = js.boot_counts(ids, reps=500, seed=1)
    assert C.shape == (501, 3) and (C[0] == 1).all() and (C[1:].sum(1) == 3).all()
    x, idx = np.array([1.0, 0.0, 0.0, 1.0]), np.array([0, 0, 1, 2])  # item a has two rows
    d = js.pooled(x, idx, C)
    assert d[0] == 0.5 and ((d >= 0) & (d <= 1)).all()


def test_default_runs():
    runs = js.default_runs()
    assert runs[("ja", "ja", "A")] == runs[("en", "en", "A")] == "results/gemma3_4b_trailfix"
    assert runs[("ja", "ja", "D")] == "results/gemma3_4b_exampleD"
    assert runs[("ja", "EN", "D")] == "results/gemma3_4b_jaswap_jaEN_D" and runs[("en", "JA", "A")] == "results/gemma3_4b_jaswap_enJA_A"
    assert runs[("ja", "RW", "A")] == "results/gemma3_4b_jaswap_jaRW_A" and len(runs) == 10


def test_end_to_end_on_stand_ins(tmp_path, monkeypatch):
    """Every swapped condition stood in by its baseline run: nothing moves, so R = 0 everywhere (habit, not wording)."""
    need = ["results/gemma3_4b_trailfix", "results/gemma3_4b_exampleD", "results/gemma3_4b_main"]
    if not all((PILOT / r / ("generations.jsonl" if r.endswith("main") else "scores.jsonl")).exists() for r in need):
        pytest.skip("baseline results not on this machine")
    monkeypatch.chdir(PILOT)
    monkeypatch.setattr(js, "REPS", 50)
    runs = {(t, i, X): ("results/gemma3_4b_trailfix" if X == "A" else "results/gemma3_4b_exampleD")
            for t, i in js.CONDS for X in js.LETTERS}
    ver = js.main(runs, tmp_path)
    assert (ver.R_ja == 0).all() and (ver.R_en == 0).all() and (ver.R_rw == 0).all()
    assert set(ver.verdict) == {"habit"} and set(ver.wording) == {"not wording"} and (ver.G > 0.3).all()
    for f in ["jaswap_copying.csv", "jaswap_gaps.csv", "jaswap_verdict.csv", "jaswap_report.md"]:
        assert (tmp_path / f).exists()
