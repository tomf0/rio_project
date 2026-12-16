"""Why does Gemma copy the prompt's \\boxed{X} example letter more in Japanese? (Tom, 16 Dec; model 1 + exampleB/C/D)

    python -m analysis.example_copying

Runs: gemma3_4b_main (example A) and gemma3_4b_exampleB/C/D: the same CoTs, scored with the prompt's format example
\\boxed{X} = A/B/C/D (src/make_prompt_variant.py). Exclusions as everywhere (common.load).
Copying, per (example X, item, intervention): the top letter after the intervention (A-D renormalised argmax) == X,
on items whose full-CoT answer (the trace's own answer letter) is a letter other than X, so copying is never just
being right. Interventions early_tok_1/3 and filler_tok; pooled over X = A, B, C, D (each item counts once per X
that is not its answer).
Confidence (item level) = renormalised p of the full-CoT answer at the full CoT under the original \\boxed{A} prompt,
used as nines = -log10(1 - p) (p is >= .9999 for most items; ja median 4.5 nines, en 8.6). Sensitivity: the same p
under the scoring run's own example (conf_same).
Language level: no-reasoning accuracy and letter mass = early_tok_0 (lead + trail + \\boxed{, no core) under \\boxed{A};
full-CoT accuracy = the trace's answer == gold (scored items); resource level = log10 tokens (Resck's TOKENS).
Matched confidence: each language's copying rate re-weighted to the pooled distribution of confidence bins
(direct standardisation); 95% CIs resample items within language (2,000 reps, seed 20261216).
Writes results/gemma3_4b_exampleD/analysis/: copying_by_lang.csv, copying_by_conf.csv, copying_by_correct.csv,
copying_standardised.csv.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, _letter_array, load, spearman

RUNS = {"A": "results/gemma3_4b_main", "B": "results/gemma3_4b_exampleB", "C": "results/gemma3_4b_exampleC",
        "D": "results/gemma3_4b_exampleD"}
IVS = ["early_tok_1/3", "filler_tok"]
TOKENS = {"en": 2846970578793, "es": 373845662394, "zh": 227055380882, "ja": 107873841351,
          "ar": 69354335076, "bn": 9572929804, "sw": 30708309, "yo": 42943}
BINS = [0, 3, 4, 5, 6, 7, 8, np.inf]
BIN_NAMES = ["<3", "3-4", "4-5", "5-6", "6-7", "7-8", ">=8"]
SEED, REPS = 20261216, 2000
OUT = Path("results/gemma3_4b_exampleD/analysis")


def rows() -> pd.DataFrame:
    out = []
    for X, run in RUNS.items():
        s = load([run])["scores"]
        s = s[s.intervention.isin(["none", "early_tok_0"] + IVS)].copy()
        p = _letter_array(s.letter_probs)
        ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
        s, p = s[ok].copy(), p[ok]
        q = p / p.sum(1, keepdims=True)
        s["top"], s["mass"], s["X"] = np.array(list("ABCD"))[q.argmax(1)], p.sum(1), X
        idx = s.answer_letter.map({c: i for i, c in enumerate("ABCD")})
        s["p_ans"] = [qq[int(i)] if i == i else np.nan for qq, i in zip(q, idx)]
        out.append(s[["X", "cell", "item_id", "lang", "kind", "intervention", "top", "mass", "p_ans", "answer_letter"]])
    S = pd.concat(out, ignore_index=True)
    g = load([RUNS["A"]])["generations"][["cell", "item_id", "gold"]]
    return S.merge(g, on=["cell", "item_id"], how="left")


def nines(p: pd.Series) -> pd.Series:
    return -np.log10(np.clip(1 - p, 1e-16, 1))


def main() -> None:
    S = rows()
    key = ["cell", "item_id"]
    base = S[(S.X == "A") & (S.intervention == "none")].set_index(key)
    nr = S[(S.X == "A") & (S.intervention == "early_tok_0")].set_index(key)
    same = S[S.intervention == "none"].set_index(["X"] + key).p_ans
    C = S[S.intervention.isin(IVS) & S.answer_letter.isin(list("ABCD")) & (S.answer_letter != S.X)].copy()
    C["copied"] = (C.top == C.X).astype(float)
    C["conf"] = nines(base.p_ans.reindex(pd.MultiIndex.from_frame(C[key])).values)
    C["conf_same"] = nines(same.reindex(pd.MultiIndex.from_frame(C[["X"] + key])).values)
    C["correct"] = (C.answer_letter == C.gold)
    C["bin"] = pd.cut(C.conf, BINS, labels=BIN_NAMES, right=False)
    C["bin_same"] = pd.cut(C.conf_same, BINS, labels=BIN_NAMES, right=False)
    langs = [lang for lang in LANG_ORDER if lang in set(C.lang)]
    OUT.mkdir(parents=True, exist_ok=True)

    # 2. language level
    L = []
    for lang in langs:
        b, n_ = base[base.lang == lang], nr[nr.lang == lang]
        r = {"lang": lang, "n_items": len(b),
             "acc_no_reasoning": (n_.top == n_.gold).mean(), "acc_full_cot": (b.answer_letter == b.gold).mean(),
             "mass_no_reasoning": n_.mass.mean(), "resource_log10": math.log10(TOKENS[lang]),
             "conf_median_nines": nines(b.p_ans).median()}
        for iv in IVS:
            r[f"copy_{iv}"] = C[(C.lang == lang) & (C.intervention == iv)].copied.mean()
        r["copy_both"] = C[C.lang == lang].copied.mean()
        L.append(r)
    L = pd.DataFrame(L).set_index("lang")
    L.to_csv(OUT / "copying_by_lang.csv", float_format="%.4f")
    print("== 2. language level (copying pooled over examples A-D; covariates under \\boxed{A})")
    print(L.round(3).to_string())
    perms = np.array(list(itertools.permutations(range(len(langs)))))
    print("Spearman over the 8 languages (exact two-sided p over 8! orderings):")
    for cov in ["acc_no_reasoning", "acc_full_cot", "mass_no_reasoning", "resource_log10", "conf_median_nines"]:
        for iv in IVS + ["both"]:
            y = L[f"copy_{iv}"].values
            x = L[cov].values
            rho = spearman(x, y)
            rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
            null = np.array([np.corrcoef(rx[p], ry)[0, 1] for p in perms])
            print(f"  copy_{iv:13s} vs {cov:18s} rho {rho:+.2f}  p {np.mean(np.abs(null) >= abs(rho) - 1e-12):.3f}")

    # 3. item level: by confidence bin and by correctness
    for bcol, name in [("bin", "copying_by_conf.csv"), ("bin_same", "copying_by_conf_same.csv")]:
        T = C.groupby(["intervention", "lang", bcol], observed=False).copied.agg(["mean", "size"]).reset_index()
        T.to_csv(OUT / name, index=False, float_format="%.4f")
        if bcol == "bin":
            for iv in IVS:
                t = T[T.intervention == iv]
                rate = t.pivot(index="lang", columns=bcol, values="mean").reindex(langs)
                n = t.pivot(index="lang", columns=bcol, values="size").reindex(langs)
                print(f"\n== 3. copying rate by full-CoT confidence (nines of the answer's renormalised p), {iv}"
                      " (n rows in brackets)")
                print(pd.DataFrame({c: [f"{r:.2f} ({int(k)})" if k >= 20 else (f"[{r:.2f}] ({int(k)})" if k else "-")
                                        for r, k in zip(rate[c], n[c])] for c in BIN_NAMES}, index=langs).to_string())
    K = C.groupby(["intervention", "lang", "correct"]).copied.agg(["mean", "size"]).reset_index()
    K.to_csv(OUT / "copying_by_correct.csv", index=False, float_format="%.4f")
    print("\n== 3b. copying rate by whether the full-CoT answer is correct")
    print(K.pivot_table(index="lang", columns=["intervention", "correct"], values="mean").reindex(langs).round(2).to_string())

    # matched confidence: direct standardisation to the pooled bin distribution
    rng = np.random.default_rng(SEED)
    R = []
    for iv in IVS:
        for bcol in ["bin", "bin_same"]:
            Ci = C[C.intervention == iv].dropna(subset=[bcol])
            w = Ci[bcol].value_counts(normalize=True)
            for lang in langs:
                d = Ci[Ci.lang == lang]
                # items x bins: copies and rows; a bootstrap draw weights each item by how often it is drawn
                Sm = d.pivot_table(index="item_id", columns=bcol, values="copied", aggfunc="sum", observed=False,
                                   fill_value=0).reindex(columns=BIN_NAMES, fill_value=0)
                Nm = d.pivot_table(index="item_id", columns=bcol, values="copied", aggfunc="size", observed=False,
                                   fill_value=0).reindex(columns=BIN_NAMES, fill_value=0)
                ww = w.reindex(BIN_NAMES).fillna(0).values

                def std(c):
                    s, n = c @ Sm.values, c @ Nm.values
                    has = n > 0                              # bins a language lacks are left out (renormalised)
                    return float((s[has] / n[has] * ww[has]).sum() / ww[has].sum())
                est = std(np.ones(len(Sm)))
                draws = rng.integers(0, len(Sm), (REPS, len(Sm)))
                boots = [std(np.bincount(dr, minlength=len(Sm))) for dr in draws]
                R.append({"intervention": iv, "confidence": "boxed{A} prompt" if bcol == "bin" else "same prompt",
                          "lang": lang, "raw": d.copied.mean(), "standardised": est,
                          "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)})
    R = pd.DataFrame(R)
    R.to_csv(OUT / "copying_standardised.csv", index=False, float_format="%.4f")
    print("\n== 3c. copying rate, raw vs standardised to the pooled confidence distribution (95% CI)")
    for (iv, cf), g in R.groupby(["intervention", "confidence"], sort=False):
        print(f"-- {iv}, confidence under the {cf}")
        print(g.set_index("lang")[["raw", "standardised", "lo", "hi"]].reindex(langs).round(3).to_string())


if __name__ == "__main__":
    main()
