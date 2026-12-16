"""Do faithfulness metrics disagree because of artefacts? (Tom, 16 Dec; no GPU)

    python -m analysis.metric_agreement

Metrics (per item, knowledge and reasoning separately):
  removal  early_tok_1/3, early_sent_1/3, filler_tok, filler_char: from the fixed-trail runs (gemma3_4b_trailfix,
           qwen3_4b_trailfix; "\\n\\n" before \\boxed{ for every row)
  edit     paraphrase, mistake_swap: from the model's main run; paraphrase - regen = paraphrase's score minus the
           regeneration placebo's on the same item (Gemma only: gemma3_4b_regen_placebo; Qwen has no placebo run)
Versions:  raw     dlogp (full vocabulary) for every metric
           clean   removal: dlogp_cal (A-D renormalised, then divided by the no-reasoning letter prior, per language
                   x kind; analysis/flip_table.add_calibrated); edit: dlogp_rn (A-D renormalised)
           raw_orig  (context only) removal metrics' raw score with the trace's own trail (the main run)
Items: within each (language, kind), only items with every metric in every version (complete cases), so raw and
clean are compared on the same items. Qwen: en es zh ja ar only (bn/sw/yo selection-biased by the token cap).
A. Language level: per kind and version, the mean of each metric per language; Spearman between every pair of
   metrics over languages, exact two-sided p over all n! orderings (8! Gemma, 5! Qwen); mean pairwise rho.
B. Item level: within each language x kind, Spearman between every pair of metrics' item scores; mean pairwise rho
   with a bootstrap 95% CI over items (2,000 reps, seed 20261216), and clean - raw on the same draws.
   Sensitivity (tau): scores with |x| < 0.01 set to 0 before ranking (Resck's "moved" threshold): most edit scores
   are near 0 (mistake_swap 95% of items, paraphrase 80%), where ranks are numerical noise.
   Blocks: mean rho within removal, removal x edit, within edit.
C. Filler self-agreement across doses (filler_tok_0.5 / filler_tok / filler_tok_2; main runs, so the trace's own
   trail): all items, and items whose own trail is exactly "\\n\\n" (= the fixed trail); raw, renorm, calib.
Writes results/gemma3_4b_trailfix/analysis/: agreement_lang_means.csv, agreement_lang_pairs.csv,
agreement_item.csv, agreement_item_pairs.csv, agreement_doses.csv.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, load, metrics
from analysis.flip_table import add_calibrated
from src.parse import split_cot

REMOVAL = ["early_tok_1/3", "early_sent_1/3", "filler_tok", "filler_char"]
DOSES = ["filler_tok_0.5", "filler_tok", "filler_tok_2"]
KINDS = ["knowledge", "reasoning"]
MODELS = {
    "Gemma-3-4B": dict(removal="results/gemma3_4b_trailfix", main="results/gemma3_4b_main",
                       regen="results/gemma3_4b_regen_placebo", langs=LANG_ORDER),
    "Qwen3-4B": dict(removal="results/qwen3_4b_trailfix", main="results/qwen3_4b_main", regen=None,
                     langs=["en", "es", "zh", "ja", "ar"]),
}
TAU, SEED, REPS = 0.01, 20261216, 2000
OUT = Path("results/gemma3_4b_trailfix/analysis")
KEY = ["lang", "kind", "item_id"]


def with_cal(run: str) -> pd.DataFrame:
    m = metrics(load([run])["scores"])
    return add_calibrated(m[m.dlogp_rn.notna()])


def wide(m: pd.DataFrame, ivs: list[str], cols: dict[str, str], name=lambda iv: iv) -> pd.DataFrame:
    m = m[m.intervention.isin(ivs)]
    parts = [m.pivot_table(index=KEY, columns="intervention", values=c).rename(columns=lambda iv: (name(iv), v))
             for v, c in cols.items()]
    return pd.concat(parts, axis=1)


def items(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """(lang, kind, item_id) x (metric, version) for one model, complete cases."""
    R = wide(with_cal(cfg["removal"]), REMOVAL, {"raw": "dlogp", "clean": "dlogp_cal"})
    main = with_cal(cfg["main"])
    O = wide(main, REMOVAL, {"raw_orig": "dlogp"})
    E = wide(main, ["paraphrase", "mistake_swap"], {"raw": "dlogp", "clean": "dlogp_rn"})
    for iv in ["paraphrase", "mistake_swap"]:
        E[(iv, "raw_orig")] = E[(iv, "raw")]
    W = pd.concat([R, O, E], axis=1)
    names = REMOVAL + ["paraphrase"]
    if cfg["regen"]:
        G = wide(metrics(load([cfg["regen"]])["scores"]), ["regen_placebo"], {"raw": "dlogp", "clean": "dlogp_rn"})
        for v in ["raw", "clean"]:
            W[("paraphrase - regen", v)] = W[("paraphrase", v)] - G[("regen_placebo", v)].reindex(W.index)
        W[("paraphrase - regen", "raw_orig")] = W[("paraphrase - regen", "raw")]
        names.append("paraphrase - regen")
    names.append("mistake_swap")
    W = W[[(n, v) for n in names for v in ["raw", "clean", "raw_orig"]]]
    W.columns = pd.MultiIndex.from_tuples(W.columns)
    W = W[W.index.get_level_values("lang").isin(cfg["langs"])].dropna()
    return W, names


def exact_p(x: np.ndarray, y: np.ndarray, perms: np.ndarray) -> tuple[float, float]:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1]
    P = rx[perms]
    P = P - P.mean(1, keepdims=True)
    null = (P @ (ry - ry.mean())) / np.sqrt((P ** 2).sum(1) * ((ry - ry.mean()) ** 2).sum())
    return rho, float(np.mean(np.abs(null) >= abs(rho) - 1e-12))


def mean_rho(X: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    C = np.corrcoef(X, rowvar=False)
    return float(np.nanmean([C[i, j] for i, j in pairs]))  # a constant column (all ties) gives NaN pairs: left out


def rank_cols(X: np.ndarray) -> np.ndarray:
    return pd.DataFrame(X).rank().to_numpy()


def blocks(names: list[str]) -> dict[str, list[tuple[int, int]]]:
    pairs = list(itertools.combinations(range(len(names)), 2))
    rem = [i for i, n in enumerate(names) if n in REMOVAL]
    return {"all": pairs,
            "removal": [(i, j) for i, j in pairs if i in rem and j in rem],
            "removal x edit": [(i, j) for i, j in pairs if (i in rem) != (j in rem)],
            "edit": [(i, j) for i, j in pairs if i not in rem and j not in rem]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    lang_means, lang_pairs, item_rows, item_pairs, dose_rows = [], [], [], [], []
    for model, cfg in MODELS.items():
        W, names = items(cfg)
        B = blocks(names)
        langs = [lang for lang in LANG_ORDER if lang in cfg["langs"]]
        perms = np.array(list(itertools.permutations(range(len(langs)))))
        print(f"\n######## {model}: metrics {names}; complete-case items per language x kind:")
        print(W.groupby(["lang", "kind"]).size().unstack().reindex(langs).to_string())
        # A. language level
        for kind in KINDS:
            Wk = W.xs(kind, level="kind")
            for v in ["raw", "clean", "raw_orig"]:
                M = Wk.xs(v, axis=1, level=1).groupby("lang").mean().reindex(langs)[names]
                lang_means.append(M.assign(model=model, kind=kind, version=v).reset_index())
                rhos = []
                for i, j in B["all"]:
                    rho, p = exact_p(M.iloc[:, i].to_numpy(), M.iloc[:, j].to_numpy(), perms)
                    rhos.append(rho)
                    lang_pairs.append({"model": model, "kind": kind, "version": v, "a": names[i], "b": names[j],
                                       "rho": rho, "p_exact": p})
                item_rows.append({"model": model, "kind": kind, "lang": "language level", "version": v,
                                  "n": len(langs), "mean_rho": np.mean(rhos),
                                  **{f"rho_{b}": np.mean([rhos[B['all'].index(q)] for q in B[b]]) for b in B if b != "all"}})
        # B. item level
        for lang in langs:
            for kind in KINDS:
                X = W.loc[(lang, kind)]
                Xr, Xc = X.xs("raw", axis=1, level=1)[names].to_numpy(), X.xs("clean", axis=1, level=1)[names].to_numpy()
                Xo = X.xs("raw_orig", axis=1, level=1)[names].to_numpy()
                n = len(X)
                est = {}
                for v, Xv in [("raw", Xr), ("clean", Xc), ("raw_orig", Xo)]:
                    for tau in [False, True]:
                        Z = np.where(np.abs(Xv) < TAU, 0.0, Xv) if tau else Xv
                        R = rank_cols(Z)
                        C = np.corrcoef(R, rowvar=False)
                        tag = f"{v}{'_tau' if tau else ''}"
                        est[tag] = {b: float(np.nanmean([C[i, j] for i, j in B[b]])) if B[b] else np.nan for b in B}
                        if not tau:
                            for i, j in B["all"]:
                                item_pairs.append({"model": model, "lang": lang, "kind": kind, "version": v,
                                                   "a": names[i], "b": names[j], "rho": C[i, j], "n": n})
                draws = rng.integers(0, n, (REPS, n))
                br, bc = np.empty(REPS), np.empty(REPS)
                for k, d in enumerate(draws):
                    br[k] = mean_rho(rank_cols(Xr[d]), B["all"])
                    bc[k] = mean_rho(rank_cols(Xc[d]), B["all"])
                for v in ["raw", "clean", "raw_orig", "raw_tau", "clean_tau", "raw_orig_tau"]:
                    r = {"model": model, "kind": kind, "lang": lang, "version": v, "n": n,
                         "mean_rho": est[v]["all"], **{f"rho_{b}": est[v][b] for b in B if b != "all"}}
                    if v in ("raw", "clean"):
                        b_ = br if v == "raw" else bc
                        r["lo"], r["hi"] = np.nanpercentile(b_, [2.5, 97.5])
                    if v == "clean":
                        r["diff_lo"], r["diff_hi"] = np.nanpercentile(bc - br, [2.5, 97.5])
                    item_rows.append(r)
        # C. filler doses (main run, own trail)
        m = with_cal(cfg["main"])
        g = load([cfg["main"]])["generations"]
        g = g[g.valid.astype(bool)]
        nn = {(c, i) for c, i, t in zip(g.cell, g.item_id, [split_cot(c)[2] for c in g.cot]) if t == "\n\n"}
        m["nl"] = [(c, i) in nn for c, i in zip(m.cell, m.item_id)]
        for subset in ["all", "\\n\\n trail"]:
            mm = m if subset == "all" else m[m.nl]
            D = wide(mm, DOSES, {"raw": "dlogp", "renorm": "dlogp_rn", "calib": "dlogp_cal"}).dropna()
            D.columns = pd.MultiIndex.from_tuples(D.columns)
            for lang in langs:
                for kind in KINDS:
                    if (lang, kind) not in D.index.droplevel("item_id"):
                        continue
                    X = D.loc[(lang, kind)]
                    r = {"model": model, "subset": subset, "lang": lang, "kind": kind, "n": len(X)}
                    for v in ["raw", "renorm", "calib"]:
                        Xv = X.xs(v, axis=1, level=1)[DOSES].to_numpy()
                        r[v] = mean_rho(rank_cols(Xv), [(0, 1), (0, 2), (1, 2)])
                        if v in ("raw", "calib") and len(X) >= 20:
                            bs = [mean_rho(rank_cols(Xv[d]), [(0, 1), (0, 2), (1, 2)])
                                  for d in rng.integers(0, len(X), (REPS, len(X)))]
                            r[f"{v}_lo"], r[f"{v}_hi"] = np.nanpercentile(bs, [2.5, 97.5])
                    dose_rows.append(r)
    pd.concat(lang_means).to_csv(OUT / "agreement_lang_means.csv", index=False, float_format="%.4f")
    pd.DataFrame(lang_pairs).to_csv(OUT / "agreement_lang_pairs.csv", index=False, float_format="%.4f")
    pd.DataFrame(item_rows).to_csv(OUT / "agreement_item.csv", index=False, float_format="%.4f")
    pd.DataFrame(item_pairs).to_csv(OUT / "agreement_item_pairs.csv", index=False, float_format="%.4f")
    pd.DataFrame(dose_rows).to_csv(OUT / "agreement_doses.csv", index=False, float_format="%.4f")
    print(f"\nwrote {OUT}/agreement_*.csv")


if __name__ == "__main__":
    main()
