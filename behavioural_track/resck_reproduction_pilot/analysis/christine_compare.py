"""Christine's traces vs model 1 (run brief 15 Dec, A6): our scores on her bf16 traces, same items.

    python -m analysis.christine_compare results/christine_bf16 results/gemma3_4b_main

Both are Gemma-3-4B-it under Resck's prompts (\\boxed{A} example; src/christine_adapter.py checked her prompts are
token-identical to ours). Hers: 400 items per language, en es zh ja ar bn yo, bf16, 1,024-token cap; ours: fp32,
2,048. The CoTs themselves differ (her own generations). Paired by (language, item) on traces valid in both,
capped-but-valid excluded (common.load), rows with a renormalised drop in both.
Writes to <christine run>/analysis/:
  christine_vs_model1.csv  per language: answers A (full CoT), top A-D letter A after early_tok_1/3 and after
                           filler_tok, mean renormalised drop at early_tok_1/3 in each, and hers - ours with a
                           paired bootstrap 95% CI (10,000, seed 20261216)
  christine_ja_by_answer.csv  Japanese renormalised drop by each trace's own answer (A vs not A), both sources
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, _letter_array, boot_ci, load, metrics

IVS = ["early_tok_0", "early_tok_1/3", "filler_tok"]
SEED = 20261216


def cut_rows(run: str | Path) -> pd.DataFrame:
    m = metrics(load([run])["scores"])
    m = m[m.intervention.isin(IVS)].copy()
    p = _letter_array(m.letter_probs_int)
    ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
    m["top"] = np.where(ok, np.array(list("ABCD"))[np.nan_to_num(p).argmax(1)], None)
    return m[["lang", "item_id", "kind", "intervention", "answer_letter", "top", "dlogp_rn"]]


def main(christine: str, model1: str) -> None:
    c, o = cut_rows(christine), cut_rows(model1)
    P = c.merge(o, on=["lang", "item_id", "kind", "intervention"], suffixes=("_c", "_o")).dropna(
        subset=["dlogp_rn_c", "dlogp_rn_o"])
    rng = np.random.default_rng(SEED)
    rows = []
    for lang in [lang for lang in LANG_ORDER if lang in set(P.lang)]:
        x = P[P.lang == lang]
        e, f = x[x.intervention == "early_tok_1/3"], x[x.intervention == "filler_tok"]
        d = (e.dlogp_rn_c - e.dlogp_rn_o).to_numpy()
        lo, hi = boot_ci(d, rng)
        rows.append({"language": lang, "items": len(e),
                     "answer_A_hers": (e.answer_letter_c == "A").mean(), "answer_A_model1": (e.answer_letter_o == "A").mean(),
                     "same_answer": (e.answer_letter_c == e.answer_letter_o).mean(),
                     "top_A_after_cut13_hers": (e.top_c == "A").mean(), "top_A_after_cut13_model1": (e.top_o == "A").mean(),
                     "top_A_after_filler_hers": (f.top_c == "A").mean(), "top_A_after_filler_model1": (f.top_o == "A").mean(),
                     "drop_cut13_hers": e.dlogp_rn_c.mean(), "drop_cut13_model1": e.dlogp_rn_o.mean(),
                     "hers_minus_model1": d.mean(), "ci_lo": lo, "ci_hi": hi})
    T = pd.DataFrame(rows)
    J = []
    for who, df in [("hers", c), ("model 1", o)]:
        e = df[(df.lang == "ja") & df.intervention.isin(["early_tok_1/3", "filler_tok"])].dropna(subset=["dlogp_rn"])
        g = e.assign(answer_is_A=e.answer_letter == "A").groupby(["intervention", "answer_is_A"]).dlogp_rn
        J.append(g.agg(["mean", "size"]).reset_index().assign(source=who))
    J = pd.concat(J)[["source", "intervention", "answer_is_A", "mean", "size"]].rename(columns={"mean": "drop", "size": "n"})
    dest = Path(christine) / "analysis"
    dest.mkdir(exist_ok=True)
    T.to_csv(dest / "christine_vs_model1.csv", index=False)
    J.to_csv(dest / "christine_ja_by_answer.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))
    print("\n" + J.round(2).to_string(index=False))
    print(f"wrote {dest}/christine_vs_model1.csv, christine_ja_by_answer.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
