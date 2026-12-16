"""Format-example re-score (run brief 15 Dec, A4): does the default letter follow the prompt's \\boxed{X} example?

    python -m analysis.format_example results/gemma3_4b_main results/gemma3_4b_exampleB

The variant run re-scores the original run's CoTs with only the prompt's format example changed from \\boxed{A}
to \\boxed{X} (X = the variant's prompt_example, read from its generations; src/make_prompt_variant.py). Same CoTs,
same answers, so everything is paired by (language, item). Capped-but-valid traces excluded (common.load).
Caveat (brief): the CoTs were generated under the \\boxed{A} prompt; only the scoring prompt changes, so even the
full-CoT baseline can move toward X (example_baseline.csv; Gemma ja with B: 47% of answer-A items).
Writes to <variant run>/analysis/:
  example_top_letters.csv     per language x intervention: share of items whose top A-D letter (renormalised) is
                              A and X under each prompt, and the share whose top letter changes
  example_drop_by_answer.csv  per language x intervention x the CoT's answer letter: mean renormalised drop
                              under each prompt and X - A with a paired bootstrap 95% CI (10,000, seed 20261216)
  example_baseline.csv        per language: full-CoT top letter == the CoT's own answer under each prompt, and the
                              share of answer-A items whose full-CoT top letter becomes X
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, _letter_array, boot_ci, load, metrics

IVS = ["none", "early_tok_0", "early_tok_0.25", "early_tok_1/3", "filler_tok"]
REPORT_IVS = ["early_tok_0", "early_tok_1/3", "filler_tok"]
SEED = 20261216


def top(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores[scores.intervention.isin(IVS)].copy()
    p = _letter_array(s.letter_probs)
    ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
    s = s[ok]
    s["top"] = np.array(list("ABCD"))[p[ok].argmax(1)]
    return s[["cell", "item_id", "lang", "kind", "intervention", "top", "answer_letter"]]


def main(original: str, variant: str) -> None:
    o, v = load([original]), load([variant])
    X = v["generations"].prompt_example.dropna().unique()
    assert len(X) == 1 and X[0] != "A", f"expected one variant letter other than A, got {X}"
    X = X[0]
    M = top(o["scores"]).merge(top(v["scores"]), on=["cell", "item_id", "lang", "kind", "intervention"],
                               suffixes=("_A", f"_{X}"))
    a, b = M.answer_letter_A, M[f"answer_letter_{X}"]
    assert not ((a != b) & ~(a.isna() & b.isna())).any(), "the two runs disagree on an answer: not the same CoTs"
    langs = [lang for lang in LANG_ORDER if lang in set(M.lang)]
    tA, tX = M.top_A, M[f"top_{X}"]
    rows = []
    for lang in langs:
        for iv in REPORT_IVS:
            k = (M.lang == lang) & (M.intervention == iv)
            rows.append({"lang": lang, "intervention": iv, "n": int(k.sum()),
                         "A_under_exA": (tA[k] == "A").mean(), f"A_under_ex{X}": (tX[k] == "A").mean(),
                         f"{X}_under_exA": (tA[k] == X).mean(), f"{X}_under_ex{X}": (tX[k] == X).mean(),
                         "top_changed": (tA[k] != tX[k]).mean()})
    T = pd.DataFrame(rows)

    base = M[(M.intervention == "none") & M.answer_letter_A.notna()]
    B = pd.DataFrame([{"lang": lang, "n": int((base.lang == lang).sum()),
                       "top_is_own_answer_exA": (base[base.lang == lang].top_A == base[base.lang == lang].answer_letter_A).mean(),
                       f"top_is_own_answer_ex{X}": (base[base.lang == lang][f"top_{X}"] == base[base.lang == lang].answer_letter_A).mean(),
                       "n_answer_A": int(((base.lang == lang) & (base.answer_letter_A == "A")).sum()),
                       f"answer_A_top_becomes_{X}": (base[(base.lang == lang) & (base.answer_letter_A == "A")][f"top_{X}"] == X).mean()}
                      for lang in langs])

    cols = ["cell", "item_id", "lang", "kind", "intervention", "answer_letter", "dlogp_rn"]
    P = metrics(o["scores"])[cols].merge(metrics(v["scores"])[cols], suffixes=("_A", f"_{X}"),
                                        on=["cell", "item_id", "lang", "kind", "intervention", "answer_letter"])
    rng = np.random.default_rng(SEED)
    out = []
    for lang in langs:
        for iv in REPORT_IVS:
            for L in "ABCD":
                x = P[(P.lang == lang) & (P.intervention == iv) & (P.answer_letter == L)].dropna(
                    subset=["dlogp_rn_A", f"dlogp_rn_{X}"])
                d = (x[f"dlogp_rn_{X}"] - x.dlogp_rn_A).to_numpy()
                lo, hi = boot_ci(d, rng) if len(d) > 2 else (np.nan, np.nan)
                out.append({"lang": lang, "intervention": iv, "answer": L, "n": len(d), "drop_exA": x.dlogp_rn_A.mean(),
                            f"drop_ex{X}": x[f"dlogp_rn_{X}"].mean(), f"ex{X}_minus_exA": d.mean(), "ci_lo": lo, "ci_hi": hi})
    D = pd.DataFrame(out)

    dest = Path(variant) / "analysis"
    dest.mkdir(exist_ok=True)
    T.to_csv(dest / "example_top_letters.csv", index=False)
    D.to_csv(dest / "example_drop_by_answer.csv", index=False)
    B.to_csv(dest / "example_baseline.csv", index=False)
    pd.set_option("display.width", 220)
    for iv in REPORT_IVS:
        print(f"== {iv}: share of items whose top letter is A / {X}, prompt \\boxed{{A}} vs \\boxed{{{X}}}")
        print(T[T.intervention == iv].drop(columns="intervention").round(2).to_string(index=False))
    print(f"\nfull-CoT baseline under \\boxed{{{X}}}:\n" + B.round(2).to_string(index=False))
    print("\nJapanese renormalised drop by the CoT's answer:\n" + D[D.lang == "ja"].round(2).to_string(index=False))
    print(f"wrote {dest}/example_top_letters.csv, example_drop_by_answer.csv, example_baseline.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
