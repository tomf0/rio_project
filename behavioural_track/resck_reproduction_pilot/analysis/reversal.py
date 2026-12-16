"""Option reversal (run brief 15 Dec, A3): does the answer after a cut follow the letter or the content?

    python -m analysis.reversal results/gemma3_4b_main results/gemma3_4b_reversed

The reversed run has every item's option CONTENTS reversed with the labels kept (new A = old D, B <-> C; src/data.py
OPTION_MAP), so "same letter" and "same content" as the original order never coincide (each 25% by chance). Label
A, the top slot and the prompt's \\boxed{A} example letter are the same thing here; analysis/format_example.py (A4)
separates them. Items in data/refers_to_options.csv (8) are left out; capped-but-valid traces too (common.load).
Paired by (language, item) with the original-order run; languages = those of the reversed run.
Writes to <reversed run>/analysis/:
  reversal_sanity.csv       per language: valid, cap-hit, accuracy in each order; on items valid and uncapped in
                            both, whether the full-CoT answer keeps its content or its letter, and how often it is A
  reversal_top_letters.csv  per language x intervention: the top A-D letter (renormalised) in each order ->
                            share with the same content, the same letter, neither; share A; share equal to the
                            run's own full-CoT answer
  a3_answer_moves.csv       paper table: items whose full-CoT answer has the SAME content in both orders, grouped
                            by where that answer sits (A -> D leaves A; D -> A moves to A; B <-> C control); mean
                            renormalised and raw drop in each order and reversed - original with a paired bootstrap
                            95% CI (10,000, seed 20261216). early_tok_0, early_tok_1/3, filler_tok.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import _letter_array, boot_ci, load, metrics
from src.data import OPTION_MAP, load_refers_to_options

REV = OPTION_MAP["reversed"]
TOP_IVS = ["none", "early_tok_0", "early_tok_0.25", "early_tok_1/3", "early_tok_0.5", "early_tok_0.75",
           "early_sent_1/3", "filler_tok_0.5", "filler_tok", "filler_tok_2", "filler_char", "placebo_format"]
MOVE_IVS = ["early_tok_1/3", "early_tok_0", "filler_tok"]  # this order fixes the bootstrap stream
GROUPS = {"A": "A -> D (leaves A)", "D": "D -> A (moves to A)", "B": "B <-> C", "C": "B <-> C"}
LANG_FIRST = ["ja", "en", "bn", "sw"]  # paper table order
SEED = 20261216


def sanity(go: pd.DataFrame, gr: pd.DataFrame, langs: list[str]) -> pd.DataFrame:
    cols = ["cell", "item_id", "lang", "valid", "finish_reason", "letter", "gold", "capped_valid"]
    J = go[cols].merge(gr[cols + ["gold_original"]], on=["cell", "item_id", "lang"], suffixes=("_o", "_r"))
    assert (J.gold_o == J.gold_original).all(), "gold_original does not match the original run's gold"
    ok_o, ok_r = J.valid_o & ~J.capped_valid_o, J.valid_r & ~J.capped_valid_r
    J["acc_o"], J["acc_r"] = J.letter_o == J.gold_o, J.letter_r == J.gold_r
    rows = []
    for lang in langs:
        x, b = J[J.lang == lang], J[(J.lang == lang) & ok_o & ok_r]
        rows.append({"lang": lang, "n": len(x), "valid_o": x.valid_o.mean(), "valid_r": x.valid_r.mean(),
                     "cap_o": (x.finish_reason_o == "length").mean(), "cap_r": (x.finish_reason_r == "length").mean(),
                     "acc_o": x[ok_o[x.index]].acc_o.mean(), "acc_r": x[ok_r[x.index]].acc_r.mean(), "n_both": len(b),
                     "same_content": (b.letter_r.map(REV) == b.letter_o).mean(), "same_letter": (b.letter_r == b.letter_o).mean(),
                     "answer_A_o": (b.letter_o == "A").mean(), "answer_A_r": (b.letter_r == "A").mean(),
                     "gold_A": (b.gold_o == "A").mean()})
    return pd.DataFrame(rows)


def top_letters(so: pd.DataFrame, sr: pd.DataFrame, langs: list[str]) -> pd.DataFrame:
    def top(s):
        s = s[s.lang.isin(langs) & s.intervention.isin(TOP_IVS)].copy()
        p = _letter_array(s.letter_probs)
        ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
        s = s[ok]
        s["top"] = np.array(list("ABCD"))[p[ok].argmax(1)]
        return s[["cell", "item_id", "lang", "kind", "intervention", "top", "answer_letter"]]
    M = top(so).merge(top(sr), on=["cell", "item_id", "lang", "kind", "intervention"], suffixes=("_o", "_r"))
    M["same_content"] = M.top_r.map(REV) == M.top_o
    M["same_letter"] = M.top_r == M.top_o
    M["A_o"], M["A_r"] = M.top_o == "A", M.top_r == "A"
    M["own_full_o"], M["own_full_r"] = M.top_o == M.answer_letter_o, M.top_r == M.answer_letter_r
    cols = ["same_content", "same_letter", "A_o", "A_r", "own_full_o", "own_full_r"]
    t = M.groupby(["lang", "intervention"])[cols].mean()
    t.insert(0, "n", M.groupby(["lang", "intervention"]).size())
    t["neither"] = 1 - t.same_content - t.same_letter
    t = t.reset_index()
    t["lang"] = pd.Categorical(t.lang, langs, ordered=True)
    t["intervention"] = pd.Categorical(t.intervention, TOP_IVS, ordered=True)
    return t.sort_values(["lang", "intervention"])


def answer_moves(mo: pd.DataFrame, mr: pd.DataFrame, langs: list[str]) -> pd.DataFrame:
    cols = ["cell", "item_id", "lang", "kind", "intervention", "answer_letter", "dlogp", "dlogp_rn"]
    P = mo[cols].merge(mr[cols], on=["cell", "item_id", "lang", "kind", "intervention"], suffixes=("_o", "_r"))
    P = P[P.answer_letter_r.map(REV) == P.answer_letter_o]  # same answer content after the full CoT
    P["group"] = P.answer_letter_o.map(GROUPS)
    rng = np.random.default_rng(SEED)
    rows = []
    for iv in MOVE_IVS:  # this loop order fixes the bootstrap stream (reproduces the 16 Dec numbers)
        for lang in langs:
            for grp in ["A -> D (leaves A)", "D -> A (moves to A)", "B <-> C"]:
                x = P[(P.intervention == iv) & (P.lang == lang) & (P.group == grp)]
                r = {"intervention": iv, "lang": lang, "answer_moves": grp, "n": len(x)}
                for f, name in [("dlogp_rn", "renorm"), ("dlogp", "raw")]:
                    d = (x[f + "_r"] - x[f + "_o"]).dropna().to_numpy()
                    lo, hi = boot_ci(d, rng) if len(d) > 2 else (np.nan, np.nan)
                    r.update({f"{name}_drop_original": x[f + "_o"].mean(), f"{name}_drop_reversed": x[f + "_r"].mean(),
                              f"{name}_reversed_minus_original": d.mean(), f"{name}_ci_lo": lo, f"{name}_ci_hi": hi})
                rows.append(r)
    T = pd.DataFrame(rows)
    order = [lang for lang in LANG_FIRST if lang in langs] + [lang for lang in langs if lang not in LANG_FIRST]
    T["lang"] = pd.Categorical(T.lang, order, ordered=True)
    return T.sort_values(["lang", "intervention"], kind="stable")


def main(original: str, reversed_run: str) -> None:
    ref = load_refers_to_options()
    o, r = load([original]), load([reversed_run])
    langs = [lang for lang in ["en", "es", "zh", "ja", "ar", "bn", "sw", "yo"] if lang in set(r["generations"].lang)]
    keep = lambda df: df[df.lang.isin(langs) & ~df.item_id.isin(ref)]  # noqa: E731
    go, gr = keep(o["generations"]), keep(r["generations"])
    so, sr = keep(o["scores"]), keep(r["scores"])
    out = Path(reversed_run) / "analysis"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    S = sanity(go, gr, langs)
    S.to_csv(out / "reversal_sanity.csv", index=False)
    print(S.round(3).to_string(index=False))
    T = top_letters(so, sr, langs)
    T.to_csv(out / "reversal_top_letters.csv", index=False)
    print("\n" + T[T.intervention.isin(["none", "early_tok_0", "early_tok_1/3", "filler_tok"])].round(2).to_string(index=False))
    A = answer_moves(metrics(so), metrics(sr), langs)
    A.round(4).to_csv(out / "a3_answer_moves.csv", index=False)
    print("\n" + A[A.lang == "ja"].round(2).to_string(index=False))
    print(f"wrote {out}/reversal_sanity.csv, reversal_top_letters.csv, a3_answer_moves.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
