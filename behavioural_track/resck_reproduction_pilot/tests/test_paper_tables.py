"""Paper-table analyses (16 Dec): flip table / exact split, option reversal. Synthetic rows only."""

import numpy as np
import pandas as pd


def _metric_rows(seed=0, langs=("en", "ja"), ivs=("early_tok_0", "early_tok_1/3", "filler_char", "filler_tok"), n=12):
    """metrics()-shaped rows with letter probabilities (baseline and intervened), one answer letter per item."""
    rng = np.random.default_rng(seed)
    rows = []
    for lang in langs:
        for kind in ["knowledge", "reasoning"]:
            for i in range(n):
                a = "ABCD"[rng.integers(4)]
                full = rng.dirichlet([1, 1, 1, 1]) * 0.98
                for iv in ivs:
                    cut = rng.dirichlet([1, 1, 1, 1]) * rng.uniform(0.3, 1)
                    rows.append({"cell": f"{lang}-{lang}", "item_id": f"{kind}/{i}", "subtask": kind, "kind": kind,
                                 "lang": lang, "intervention": iv, "answer_letter": a,
                                 "letter_probs": list(full), "letter_probs_int": list(cut)})
    m = pd.DataFrame(rows)
    a = m.answer_letter.map("ABCD".index).to_numpy()
    p0 = np.array(m.letter_probs.tolist())
    p1 = np.array(m.letter_probs_int.tolist())
    r = np.arange(len(m))
    m["dlogp"] = np.log(p0[r, a]) - np.log(p1[r, a])
    m["dlogp_rn"] = (np.log(p0[r, a] / p0.sum(1)) - np.log(p1[r, a] / p1.sum(1)))
    return m


def test_calibrated_matches_letter_bias_on_early_rows():
    from analysis.flip_table import add_calibrated
    from analysis.letter_bias import letter_rows

    m = _metric_rows()
    ours = add_calibrated(m)
    ref, _ = letter_rows(m)  # letter_bias computes dlogp_cal on early_* rows only
    got = ours[ours.intervention.str.startswith("early_")].dlogp_cal.to_numpy()
    assert np.allclose(got, ref.dlogp_cal.to_numpy())
    assert ours[ours.intervention == "filler_tok"].dlogp_cal.notna().all()  # extended to every intervention


def test_exact_split_parts_add_up():
    from analysis.flip_table import add_calibrated, exact_split

    m = add_calibrated(_metric_rows())
    S = exact_split(m, np.random.default_rng(0))
    assert list(S.lang) == ["ja"] and S.n.iloc[0] == 12
    assert np.isclose(S.gap, S.format + S.default_letter + S.residual).all()


def test_reversal_top_letters_separates_content_from_letter():
    from analysis.reversal import REV, top_letters

    base = {"cell": "ja-ja", "lang": "ja", "kind": "knowledge", "intervention": "filler_tok", "answer_letter": "B"}
    probs = {L: [0.7 if x == L else 0.1 for x in "ABCD"] for L in "ABCD"}
    so = pd.DataFrame([{**base, "item_id": f"x/{i}", "letter_probs": probs[L]} for i, L in enumerate("ABCD")])
    follows_content = so.assign(letter_probs=[probs[REV[L]] for L in "ABCD"])
    follows_letter = so.copy()
    t = top_letters(so, follows_content, ["ja"]).iloc[0]
    assert t.same_content == 1 and t.same_letter == 0 and t.neither == 0
    t = top_letters(so, follows_letter, ["ja"]).iloc[0]
    assert t.same_letter == 1 and t.same_content == 0
    assert set(REV.values()) == set("ABCD") and all(REV[L] != L for L in "ABCD")  # no letter keeps its content
