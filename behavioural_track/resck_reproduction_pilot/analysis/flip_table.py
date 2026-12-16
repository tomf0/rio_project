"""Flip table and exact split (Tom's definition, 16 Dec; first built in claude.ai, rebuilt here).

    python -m analysis.flip_table results/<run> [B=20000] [refine=1]

Per item score: drop = log p(a | full CoT) - log p(a | intervened), a = the model's answer after the full CoT,
read at the "\\boxed{" position. Three forms, every one floored at -25 (analysis/common.py):
  raw     dlogp      p over the full vocabulary (Resck's)
  renorm  dlogp_rn   p over A-D renormalised to 1
  calib   dlogp_cal  the renormalised p divided letter-wise by a prior q, then renormalised over A-D; q = the mean
                     renormalised p at early_tok_0 (no reasoning) over items, per language x kind. Both the full
                     and the intervened row are divided by q. This is analysis/letter_bias.py's definition,
                     applied here to every intervention (letter_bias only computes it for early_* rows).
Cells (42): 7 non-English languages x 2 kinds (knowledge, reasoning) x 3 interventions (early_tok_1/3,
filler_char, filler_tok). Test per cell: paired by item with English (items scored in both); d_i = score_lang -
score_en; statistic mean d; two-sided sign-flip permutation, B draws, each cell on its own stream (the keys and
seed of analysis/significance.py, so its numbers reproduce). Holm over the 42 cells, separately per form.
Count = cells with Holm p < 0.05 and mean d > 0 ("relies more than English"); cells with d < 0 and sign flips
between forms are listed too.
refine=1: every cell with Holm p in [0.01, 0.15] is re-run with 100,000 draws on three independent seeds and
Holm re-applied with that p substituted (model 1: renorm yo filler_char knowledge 0.058 at 20,000 -> 0.037-0.043).
Exact split (knowledge, early_tok_1/3, items with all three forms in both languages): gap to English =
format (raw - renorm) + default letter (renorm - calib) + residual (calib), paired bootstrap 95% CI on the residual.
Model 1 (capped-but-valid excluded): 17 -> 7 -> 3; ja 1.56 = .32 + .80 + .44, bn 3.14 = 1.30 + .41 + 1.43,
sw 1.39 = .70 + .06 + .63, yo 1.19 = .72 + .01 + .46 (1.21 = ... + .48 with the one capped yo trace kept).
Writes <run>/analysis/flip_table.csv, exact_split.csv and, with refine=1, flip_refined.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, LOGP_FLOOR, _letter_array, load, metrics
from analysis.significance import SEED, holm, holm_multiplier, level_p, rng_for

IVS = ["early_tok_1/3", "filler_char", "filler_tok"]
KINDS = ["knowledge", "reasoning"]
FORMS = {"raw": "dlogp", "renorm": "dlogp_rn", "calib": "dlogp_cal"}
NO_REASONING = "early_tok_0"
B_PERM, B_REFINE, B_BOOT = 20_000, 100_000, 10_000
REFINE_SEEDS, REFINE_LO, REFINE_HI = (20261209, 1, 2), 0.01, 0.15
SEED_SPLIT = 20261216


def add_calibrated(m: pd.DataFrame) -> pd.DataFrame:
    """dlogp_cal on every row with dlogp_rn (module docstring); the prior q comes from the early_tok_0 rows."""
    m = m.copy()
    m["dlogp_cal"] = np.nan
    L = m[m.dlogp_rn.notna()]
    r_full, r_int = _letter_array(L.letter_probs), _letter_array(L.letter_probs_int)
    r_full /= r_full.sum(1, keepdims=True)
    r_int /= r_int.sum(1, keepdims=True)
    no_r = (L.intervention == NO_REASONING).to_numpy()
    if not no_r.any():
        raise ValueError(f"no {NO_REASONING} rows: the prior q cannot be estimated")
    q = (pd.DataFrame(r_int[no_r], columns=list("ABCD"), index=L.index[no_r]).join(L[["lang", "kind"]])
         .groupby(["lang", "kind"]).mean())
    Q = q.loc[list(zip(L.lang, L.kind)), list("ABCD")].to_numpy()
    c_full, c_int = r_full / Q, r_int / Q
    c_full /= c_full.sum(1, keepdims=True)
    c_int /= c_int.sum(1, keepdims=True)
    a = L.answer_letter.map("ABCD".index).to_numpy().astype(int)
    i = np.arange(len(a))
    with np.errstate(divide="ignore"):
        m.loc[L.index, "dlogp_cal"] = (np.maximum(np.log(c_full[i, a]), LOGP_FLOOR)
                                       - np.maximum(np.log(c_int[i, a]), LOGP_FLOOR))
    return m


def table_metrics(run: str | Path, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """metrics() rows of the three interventions with all three forms (raw rows kept where renorm is undefined)."""
    m = metrics(load([run])["scores"] if scores is None else scores)
    m = add_calibrated(m[m.dlogp_rn.notna() | m.intervention.isin(IVS)])
    return m[m.intervention.isin(IVS)]


def cell_diffs(m: pd.DataFrame, col: str, require: str | None = None):
    """(lang, kind, iv, d) for the 42 cells; with `require`, only pairs where both rows have that column True."""
    w = m.pivot_table(index=["kind", "intervention", "item_id"], columns="lang", values=col)
    keep = m.pivot_table(index=["kind", "intervention", "item_id"], columns="lang", values=require) if require else None
    for lang in LANG_ORDER[1:]:
        for kind in KINDS:
            for iv in IVS:
                sub = w.xs((kind, iv), level=("kind", "intervention"))[[lang, "en"]].dropna()
                if keep is not None:
                    k = keep.xs((kind, iv), level=("kind", "intervention")).reindex(sub.index)
                    sub = sub[(k[lang] == 1) & (k["en"] == 1)]
                yield lang, kind, iv, (sub[lang] - sub["en"]).to_numpy()


def cell_tests(m: pd.DataFrame, B: int = B_PERM, require: str | None = None) -> pd.DataFrame:
    rows = []
    for form, col in FORMS.items():
        for lang, kind, iv, d in cell_diffs(m, col, require):
            key = f"{col}|levels|{lang}|{kind}|{iv}"
            rows.append({"form": form, "lang": lang, "kind": kind, "iv": iv, "n": len(d),
                         "D": d.mean() if len(d) else np.nan,
                         "p": level_p(d, B, rng_for(SEED, key)) if len(d) >= 10 else np.nan})
    T = pd.DataFrame(rows)
    T["p_holm"] = T.groupby("form").p.transform(lambda p: pd.Series(holm(p.fillna(1).to_numpy()), index=p.index))
    T["sig"] = T.p_holm < 0.05
    return T


def refine(m: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    """Cells with Holm p in [REFINE_LO, REFINE_HI]: B_REFINE draws on each of REFINE_SEEDS, Holm re-applied."""
    out = []
    for form, col in FORMS.items():
        t = T[T.form == form].reset_index(drop=True)
        diffs = {(lang, kind, iv): d for lang, kind, iv, d in cell_diffs(m, col)}
        for j in np.where(t.p_holm.between(REFINE_LO, REFINE_HI))[0]:
            r = t.loc[j]
            d = diffs[(r.lang, r.kind, r.iv)]
            k = holm_multiplier(t.p.to_numpy(), j)
            row = {"form": form, "lang": r.lang, "kind": r.kind, "iv": r.iv, "D": r.D, "p_holm_20k": r.p_holm,
                   "mc_se_holm_20k": np.sqrt(r.p * (1 - r.p) / B_PERM) * k}
            for s in REFINE_SEEDS:
                p = level_p(d, B_REFINE, rng_for(s, f"{col}|levels|{r.lang}|{r.kind}|{r.iv}"))
                pp = t.p.to_numpy().copy()
                pp[j] = p
                row[f"p_holm_seed{s}"] = holm(pp)[j]
            out.append(row)
    return pd.DataFrame(out)


def exact_split(m: pd.DataFrame, rng: np.random.Generator, kind: str = "knowledge", iv: str = "early_tok_1/3"):
    e = m[(m.kind == kind) & (m.intervention == iv)]
    rows = []
    for lang in LANG_ORDER[1:]:
        x = e[e.lang.isin([lang, "en"])].pivot_table(index="item_id", columns="lang", values=list(FORMS.values())).dropna()
        if lang not in x.columns.get_level_values(1):
            continue
        d = {f: (x[(c, lang)] - x[(c, "en")]).to_numpy() for f, c in FORMS.items()}
        res = d["calib"]
        lo, hi = np.percentile(res[rng.integers(0, len(res), (B_BOOT, len(res)))].mean(1), [2.5, 97.5])
        rows.append({"lang": lang, "n": len(res), "gap": d["raw"].mean(), "format": (d["raw"] - d["renorm"]).mean(),
                     "default_letter": (d["renorm"] - d["calib"]).mean(), "residual": res.mean(),
                     "residual_ci_lo": lo, "residual_ci_hi": hi})
    return pd.DataFrame(rows)


def summary(T: pd.DataFrame) -> str:
    lines = []
    for f in FORMS:
        t = T[T.form == f]
        lines.append(f"{f:7s} significant D>0: {int((t.sig & (t.D > 0)).sum()):2d} | D<0: {int((t.sig & (t.D < 0)).sum())}")
    W = T.pivot_table(index=["lang", "kind", "iv"], columns="form", values=["D", "p_holm"])
    W = W[[(v, f) for v in ["D", "p_holm"] for f in FORMS]]
    lines.append("\ncells with Holm p < 0.10 in any form:\n" + W[(W["p_holm"] < 0.1).any(axis=1)].round(3).to_string())
    flips = W[np.sign(W["D"]).nunique(axis=1) > 1]
    lines.append("\nsign flips of D between forms:\n" + (flips["D"].round(3).to_string() if len(flips) else "  none"))
    return "\n".join(lines)


def main(run: str, *opts: str) -> None:
    o = dict(a.split("=", 1) for a in opts)
    m = table_metrics(run)
    T = cell_tests(m, int(o.get("B", B_PERM)))
    out = Path(run) / "analysis"
    out.mkdir(exist_ok=True)
    T.to_csv(out / "flip_table.csv", index=False)
    S = exact_split(m, np.random.default_rng(SEED_SPLIT))
    S.to_csv(out / "exact_split.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary(T))
    print("\nexact split (knowledge, early_tok_1/3):\n" + S.round(2).to_string(index=False))
    if o.get("refine") == "1":
        R = refine(m, T)
        R.to_csv(out / "flip_refined.csv", index=False)
        print("\nrefined cells:\n" + R.round(3).to_string(index=False))
    print(f"wrote {out}/flip_table.csv, exact_split.csv" + (", flip_refined.csv" if o.get("refine") == "1" else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
