"""Letter (position) bias in Early Answering: does a cut CoT move the answer, or just fall back on the
model's default letter? Two new columns for the early-answering rows (Tom, 9 Dec).

    python -m analysis.letter_bias results/<run>

Rows: every early_* intervention (early_tok_0, 0.25, 1/3, 0.5, 0.75 and early_sent_1/3), knowledge and
reasoning, every language; valid items with a letter answer and A-D probabilities on both the baseline
(full CoT) row and the cut row (the rows where analysis/common.metrics defines dlogp_rn).
With r = P(A..D) renormalised over A-D (as common.add_renormalised), a = the original answer letter:

  kappa      Cohen's kappa between argmax_L r_cut(L) and argmax_L r_full(L), over the items of a
             (language, kind, intervention) cell, labels A-D. 1 = the cut never changes the top letter
             beyond chance agreement; 0 = agreement at chance given the two letter distributions.
  dlogp_cal  calibrated drop. q = the mean of r at early_tok_0 (no reasoning) over the items of the same
             language AND kind (the model's default letter distribution without reasoning). Both rows are
             divided by q and renormalised: c(L) = (r(L)/q(L)) / sum_L' r(L')/q(L'). Then
             dlogp_cal = max(log c_full(a), -25) - max(log c_cut(a), -25)   (same floor as dlogp_rn).
             A cut that only falls back to the default letter distribution then costs ~nothing on items
             whose answer the model favours by default; the drop left is the part not explained by the
             average no-reasoning preference.
  gap to en  paired mean over items with the metric defined in both languages: mean(m_l - m_en), for
             dlogp_rn and dlogp_cal, with a paired bootstrap CI over items.

Definition (decided by Tom, 9 Dec; also in CONTROLS.md): the prior q is estimated per language AND kind,
and BOTH the full-trace row and the cut row are divided by it. Check values (knowledge, early_tok_1/3,
model 1; Tom's ad-hoc run): kappa en .61 zh .45 ja .08 bn .15 sw .35; gap dlogp_rn ja 1.24 bn 1.84; gap
dlogp_cal ja 0.44 bn 1.43. (Variants, for reference only: q per language alone gives ja .49 bn 1.46;
calibrating only the cut row gives ja .45.) early_tok_0 is the row q is estimated from, so its dlogp_cal
is partly circular; it is kept for completeness.
dlogp_rn is NOT redefined here: it is taken from analysis/common.metrics. No other metric changes.
Bootstrap B = 10,000, seed 20261209 (CIs only).
Writes <run>/analysis/letter_bias.csv (per language x kind x intervention), letter_bias_rows.csv (per row:
top letters and dlogp_cal) and letter_bias_prior.csv (q per language x kind).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LOGP_FLOOR, _letter_array, boot_ci, lang_sort, load, metrics

B = 10_000
SEED = 20261209
NO_REASONING = "early_tok_0"
KINDS = ["knowledge", "reasoning"]


def kappa(x: np.ndarray, y: np.ndarray, k: int = 4) -> np.ndarray:
    """Cohen's kappa of label arrays x, y (last axis = items); works on (n,) or (B, n)."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    po = (x == y).mean(-1)
    px = np.stack([(x == L).mean(-1) for L in range(k)], -1)
    py = np.stack([(y == L).mean(-1) for L in range(k)], -1)
    pe = (px * py).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (po - pe) / (1 - pe)


def letter_rows(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Early-answering rows with top letters and dlogp_cal; and the prior q per language x kind."""
    e = m[m.intervention.str.startswith("early_") & m.dlogp_rn.notna()].copy()
    r_full, r_cut = _letter_array(e.letter_probs), _letter_array(e.letter_probs_int)
    r_full /= r_full.sum(1, keepdims=True)
    r_cut /= r_cut.sum(1, keepdims=True)
    a = e.answer_letter.map({L: i for i, L in enumerate("ABCD")}).to_numpy().astype(int)
    e["top_full"] = np.array(list("ABCD"))[r_full.argmax(1)]
    e["top_cut"] = np.array(list("ABCD"))[r_cut.argmax(1)]

    no_r = (e.intervention == NO_REASONING).to_numpy()
    prior = (pd.DataFrame(r_cut[no_r], columns=list("ABCD"), index=e.index[no_r])
             .join(e[["lang", "kind"]]).groupby(["lang", "kind"]).mean())
    prior["n"] = e[no_r].groupby(["lang", "kind"]).size()
    q = prior.loc[list(zip(e.lang, e.kind)), list("ABCD")].to_numpy()
    c_full, c_cut = r_full / q, r_cut / q
    c_full /= c_full.sum(1, keepdims=True)
    c_cut /= c_cut.sum(1, keepdims=True)
    i = np.arange(len(a))
    with np.errstate(divide="ignore"):
        e["dlogp_cal"] = np.maximum(np.log(c_full[i, a]), LOGP_FLOOR) - np.maximum(np.log(c_cut[i, a]), LOGP_FLOOR)
    cols = ["cell", "item_id", "subtask", "kind", "lang", "intervention", "answer_letter", "top_full", "top_cut",
            "dlogp_rn", "dlogp_cal"]
    return e[cols].reset_index(drop=True), prior.reset_index()


def summarise(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = []
    langs = lang_sort(rows.lang)
    for (kind, iv), g in rows.groupby(["kind", "intervention"]):
        wide = {c: g.pivot_table(index="item_id", columns="lang", values=c) for c in ["dlogp_rn", "dlogp_cal"]}
        for lang in langs:
            s = g[g.lang == lang]
            if not len(s):
                continue
            t_full = s.top_full.map("ABCD".index).to_numpy()
            t_cut = s.top_cut.map("ABCD".index).to_numpy()
            k = kappa(t_cut, t_full)[0]
            idx = rng.integers(0, len(s), (B, len(s)))  # bootstrap over items
            kb = kappa(t_cut[idx], t_full[idx])
            row = {"kind": kind, "intervention": iv, "lang": lang, "n": len(s), "kappa": k,
                   "kappa_lo": np.nanpercentile(kb, 2.5), "kappa_hi": np.nanpercentile(kb, 97.5),
                   "agree_top": (t_cut == t_full).mean(), "mean_dlogp_rn": s.dlogp_rn.mean(),
                   "mean_dlogp_cal": s.dlogp_cal.mean()}
            for c in ["dlogp_rn", "dlogp_cal"]:
                w = wide[c]
                if lang != "en" and lang in w and "en" in w:
                    d = (w[lang] - w["en"]).dropna().to_numpy()
                    lo, hi = boot_ci(d, rng, B)
                    row.update({f"gap_{c}": d.mean(), f"gap_{c}_lo": lo, f"gap_{c}_hi": hi, f"n_pair_{c}": len(d)})
            out.append(row)
    t = pd.DataFrame(out)
    t["share_left_cal"] = t.gap_dlogp_cal / t.gap_dlogp_rn  # share of the renormalised gap left after calibrating
    return t


def main(run: str) -> None:
    m = metrics(load([run])["scores"])
    rows, prior = letter_rows(m)
    rng = np.random.default_rng(SEED)
    t = summarise(rows, rng)
    out = Path(run) / "analysis"
    rows.to_csv(out / "letter_bias_rows.csv", index=False)
    prior.to_csv(out / "letter_bias_prior.csv", index=False)
    t.to_csv(out / "letter_bias.csv", index=False)
    pd.set_option("display.width", 250, "display.precision", 3)
    print(prior.to_string(index=False))
    print(t.to_string(index=False))
    print(f"wrote {out}/letter_bias.csv, letter_bias_rows.csv, letter_bias_prior.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
