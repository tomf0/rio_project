"""Regeneration placebo vs paraphrase on model 1 (run brief 15 Dec, A5): is paraphrase's resource-level slope more
than "the model regenerated the last quarter"?

    python -m analysis.regen_placebo results/gemma3_4b_main results/gemma3_4b_regen_placebo

Both interventions keep the same first-75% prefix and let Gemma continue greedily to its own answer; paraphrase
rewrites the prefix (Haiku), regen_placebo only collapses blank-line runs (whitespace, no word changes). So
regen_placebo's answer change is regeneration noise, and paraphrase - regen_placebo is the part due to the rewrite.
Paired by (language, item): only items with a scored, valid continuation under BOTH interventions (prefixes the
whitespace edit leaves unchanged have no regen_placebo row). Exclusions as everywhere (common.load: exclusions.csv,
capped-but-valid traces, perturb_exclude.jsonl).

Per item:  changed = the continuation's answer letter != the original answer (continuations.same_letter == False;
           rows whose continuation gives no letter are left out of this column only)
           dlogp   = log p(original answer | full CoT) - log p(original answer | c'), floored at -25 (common.metrics)
           flip    = Resck's behavioural flip (common.metrics)
Resource-level test = Resck's lang_test (notebooks/reliance_hypothesis.ipynb in the Reliance Hypothesis software):
cell = (subtask, language) mean; the cell values are demeaned by subtask (one model here, so model drops out);
slope of the cell value on resource level (log10 CulturaX tokens, their TOKENS) for knowledge and for reasoning,
and the difference; exact two-sided p over all 8! relabellings of the languages (same relabelling for K and R).
Writes to <regen run>/analysis/:
  regen_vs_paraphrase_by_lang.csv   per language: n, each metric for paraphrase, regen_placebo and the paired
                                    difference, with paired bootstrap 95% CIs (10,000, seed 20261216)
  regen_vs_paraphrase_lang_test.csv per metric x series (paraphrase, regen_placebo, paraphrase - regen):
                                    b_know, p_know, b_reas, p_reas, b_diff, p_diff
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, boot_ci, load, metrics

TOKENS = {"en": 2846970578793, "es": 373845662394, "zh": 227055380882, "ja": 107873841351,
          "ar": 69354335076, "bn": 9572929804, "sw": 30708309, "yo": 42943}   # Resck's notebook
RL = {lang: math.log10(v) for lang, v in TOKENS.items()}
PERMS = np.array(list(itertools.permutations([RL[lang] for lang in LANG_ORDER])))   # row 0 = identity
SEED = 20261216
METRICS = ["changed", "dlogp", "flip"]


def per_item(run: str, iv: str) -> pd.DataFrame:
    d = load([run])
    m = metrics(d["scores"])
    m = m[m.intervention == iv][["cell", "item_id", "lang", "subtask", "kind", "dlogp", "flip"]]
    c = d["continuations"]
    if "kind" in c:
        c = c[c.kind.fillna("paraphrase") == iv]
    c = c[c.valid.astype(bool)][["cell", "item_id", "same_letter"]]
    c["changed"] = c.same_letter.map({True: 0.0, False: 1.0})
    return m.merge(c[["cell", "item_id", "changed"]], on=["cell", "item_id"], how="inner")


def demean(d: pd.DataFrame, col: str, by=("subtask",)) -> np.ndarray:
    y = d[col].astype(float).values.copy()
    for b in by:
        y = y - d.groupby(b)[col].transform("mean").values
    return y + d[col].mean()


def null_slopes(sub: pd.DataFrame) -> np.ndarray:
    y = sub["_y"].values - sub["_y"].values.mean()
    X = PERMS[:, pd.Categorical(sub.lang, LANG_ORDER).codes]
    X = X - X.mean(1, keepdims=True)
    return (X @ y) / (X ** 2).sum(1)


def p_two(null: np.ndarray) -> float:
    return float(np.mean(np.abs(null) >= abs(null[0]) - 1e-12))


def lang_test(items: pd.DataFrame, col: str) -> dict:
    cells = items.groupby(["subtask", "kind", "lang"])[col].mean().reset_index().dropna(subset=[col])
    cells["_y"] = demean(cells, col)
    nk, nr = null_slopes(cells[cells.kind == "knowledge"]), null_slopes(cells[cells.kind == "reasoning"])
    nd = nk - nr
    return {"b_know": nk[0], "p_know": p_two(nk), "b_reas": nr[0], "p_reas": p_two(nr),
            "b_diff": nd[0], "p_diff": p_two(nd)}


def main(main_run: str, regen_run: str) -> None:
    P, R = per_item(main_run, "paraphrase"), per_item(regen_run, "regen_placebo")
    M = P.merge(R[["cell", "item_id"] + METRICS], on=["cell", "item_id"], suffixes=("_para", "_regen"))
    for k in METRICS:
        M[f"{k}_diff"] = M[f"{k}_para"] - M[f"{k}_regen"]
    print(f"paired items: {len(M)} (paraphrase {len(P)}, regen_placebo {len(R)})")
    rng = np.random.default_rng(SEED)
    rows = []
    for lang in [lang for lang in LANG_ORDER if lang in set(M.lang)]:
        for kind in ["all", "knowledge", "reasoning"]:
            g = M[(M.lang == lang) & ((M.kind == kind) if kind != "all" else True)]
            r = {"lang": lang, "kind": kind, "n": len(g)}
            for k in METRICS:
                for s in ["para", "regen", "diff"]:
                    x = g[f"{k}_{s}"].dropna()
                    r[f"{k}_{s}"] = x.mean()
                    if s != "para" or k == "changed":
                        r[f"{k}_{s}_lo"], r[f"{k}_{s}_hi"] = boot_ci(x.values, rng)
            rows.append(r)
    T = pd.DataFrame(rows)
    tests = pd.DataFrame([{"metric": k, "series": s, **lang_test(M, f"{k}_{c}")}
                          for k in METRICS for s, c in [("paraphrase", "para"), ("regen_placebo", "regen"),
                                                        ("paraphrase - regen", "diff")]])
    out = Path(regen_run) / "analysis"
    out.mkdir(exist_ok=True)
    T.to_csv(out / "regen_vs_paraphrase_by_lang.csv", index=False, float_format="%.4f")
    tests.to_csv(out / "regen_vs_paraphrase_lang_test.csv", index=False, float_format="%.4f")
    a = T[T.kind == "all"].set_index("lang")
    f = lambda m, s: [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(a[f"{m}_{s}"], a[f"{m}_{s}_lo"], a[f"{m}_{s}_hi"])]
    print(pd.DataFrame({"n": a.n, "changed_para": f("changed", "para"), "changed_regen": f("changed", "regen"),
                        "dlogp_para": a.dlogp_para.round(3), "dlogp_regen": f("dlogp", "regen"),
                        "dlogp_diff": f("dlogp", "diff")}, index=a.index).to_string())
    print(tests.round(4).to_string(index=False))
    print(f"wrote {out}/regen_vs_paraphrase_by_lang.csv, regen_vs_paraphrase_lang_test.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
