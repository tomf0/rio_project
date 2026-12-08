"""Row-alignment helpers (analysis/row_alignment.py); no LaBSE needed."""

import numpy as np
import pandas as pd

from analysis.row_alignment import assign_review, digit_runs, latin_tokens, longest_run, norm_digits, own_vs_other


def test_digits_are_normalised_across_scripts_and_separators():
    assert norm_digits("০১২৩ ٠١٢٣ ۴۵ ０１２") == "0123 0123 45 012"
    assert digit_runs("0.16 and 1,000") == digit_runs("0,16 y 1.000") == digit_runs("০.১৬ এবং ১,০০০")
    assert digit_runs("x = 20") != digit_runs("x = 200")  # world_religions/53 style: 200 vs 20


def test_latin_tokens_nfkc_and_case():
    assert latin_tokens("ＤＮＡ 和 Z_4") == {"dna", "z"}
    assert latin_tokens("群 S_n 的阶") - latin_tokens("the order of S_n") == set()


def test_own_vs_other_margin_and_nearest():
    sim = np.array([[0.9, 0.5, 0.1],   # own row best: margin .4
                    [0.8, 0.6, 0.2],   # row 0 is nearer: margin -.2 (misaligned?)
                    [0.1, 0.3, 0.3]])  # tie with row 1: margin 0
    own, best, margin = own_vs_other(sim)
    assert list(best) == [1, 0, 1] and np.allclose(margin, [0.4, -0.2, 0.0]) and np.allclose(own, [0.9, 0.6, 0.3])


def test_longest_run():
    assert longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == 3 and longest_run(np.array([], bool)) == 0


def test_review_lists():
    rows = []
    for lang in ["bn", "es"]:
        for i in range(10):  # reasoning study items with a digit mismatch, high margin
            rows.append({"lang": lang, "margin": 0.3 + i / 100, "in_items": True, "kind": "reasoning", "flagged_by": "digits"})
        rows.append({"lang": lang, "margin": -0.1, "in_items": False, "kind": "knowledge", "flagged_by": "labse"})
        rows.append({"lang": lang, "margin": 0.05, "in_items": True, "kind": "knowledge", "flagged_by": "latin"})
        rows.append({"lang": lang, "margin": 0.5, "in_items": True, "kind": "knowledge", "flagged_by": ""})
    r = assign_review(pd.DataFrame(rows))
    counts = r.groupby(["lang", "review"]).size().to_dict()
    assert counts[("bn", "A_misaligned")] == 1 and counts[("bn", "B_translation")] == 10  # bn: in full
    assert counts[("es", "B_translation")] == 5  # others: a sample
    assert counts[("bn", "C_low_margin")] == 1 and counts[("es", "C_low_margin")] == 6  # 5 unsampled digits + latin
    assert (r[r.flagged_by == ""].review == "").all()
