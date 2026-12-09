"""Significance tests over items (Plan 7 Dec, task 6). Every language answers the same items, so
all tests are paired by item. Holm correction within each family (one family per table).

    python -m analysis.significance results/<run> [metric=dlogp]

metric: the item-level column tested (default dlogp, the headline; e.g. dlogp_rn for the A-D
renormalised control, flip_letter). Outputs for a metric other than dlogp get a _<metric> suffix.

1. Level gaps to English (tables a, c). D_l = mean over shared items of (m_l - m_en).
   p: paired permutation, swapping the l and en values within items (= random sign flips of each
   item's difference), B_PERM draws. CI: paired bootstrap over items. Also P(l > en), the share of
   items where l moves more (ties 1/2), as a scale-free companion.
2. Agreement gaps (table b). For a metric pair, rho_l - rho_en (Spearman, average ranks), on items
   with both metrics in both languages. p: permutation swapping each item's PAIR of values between
   l and en, both rhos recomputed. CI: paired bootstrap over items. The table shows every rho_l
   with its CI; the difference is only the test statistic.
   "Equal in all languages": language labels shuffled within items over all languages (items
   with both metrics in every language); statistic = variance of rho across languages.
3. Holm within family: levels (all metrics x languages x kinds), agreement PRIMARY pairs only
   (descriptive pairs get raw p and CIs). The parametric primary pair (early 1/3 vs FF-Soft) is
   added when Christine's scores exist.
Table (d) (Resck's exact relabelling test) is not run on the pilot: 4 languages give 24
orderings, so p cannot go below ~0.08.
Writes significance_levels.csv, significance_agreement.csv, significance_equal.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import lang_sort, load, metrics

LEVEL_METRICS = ["early_tok_1/3", "early_sent_1/3", "filler_char", "filler_tok", "mistake_swap", "paraphrase"]
PRIMARY_PAIRS = [("early_tok_1/3", "filler_char"), ("filler_char", "filler_tok")]  # + (early_tok_1/3, ff_soft)
DESCRIPTIVE_PAIRS = [("early_tok_0.25", "early_tok_1/3"), ("early_tok_1/3", "early_sent_1/3"), ("mistake_swap", "paraphrase")]
B_PERM, B_BOOT = 20_000, 5_000
KINDS = ["knowledge", "reasoning"]


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def perm_p(obs: float, null: np.ndarray) -> float:
    """Two-sided permutation p with the +1 correction (never exactly 0)."""
    return (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (len(null) + 1)


def rho_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rho for each row of x and y (2-D, same shape), average ranks for ties."""
    rx = pd.DataFrame(x).rank(axis=1, method="average").to_numpy(copy=True)  # writable under pandas 3 copy-on-write
    ry = pd.DataFrame(y).rank(axis=1, method="average").to_numpy(copy=True)  # writable under pandas 3 copy-on-write
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(1) / den


# ---------------------------------------------------------------------------------------------
def level_tests(w: pd.DataFrame, langs, rng) -> pd.DataFrame:
    rows = []
    for lang in langs:
        for kind in KINDS:
            for met in LEVEL_METRICS:
                try:
                    sub = w.xs((kind, met), level=("kind", "intervention"))
                except KeyError:
                    continue
                d = (sub[lang] - sub["en"]).dropna().to_numpy()
                n = len(d)
                if n < 10:
                    continue
                null = (rng.choice([-1.0, 1.0], size=(B_PERM, n)) @ d) / n
                boots = d[rng.integers(0, n, (B_BOOT, n))].mean(1)
                rows.append({"lang": lang, "kind": kind, "metric": met, "n": n, "D": d.mean(),
                             "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                             "P_l_gt_en": ((d > 0).sum() + 0.5 * (d == 0).sum()) / n, "p": perm_p(d.mean(), null)})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t["sig_holm"] = t.p_holm < 0.05
    return t


def agreement_tests(w: pd.DataFrame, langs, rng) -> pd.DataFrame:
    rows = []
    for primary, pairs in [(True, PRIMARY_PAIRS), (False, DESCRIPTIVE_PAIRS)]:
        for a, b in pairs:
            for lang in langs:
                for kind in KINDS:
                    try:
                        A = w.xs((kind, a), level=("kind", "intervention"))
                        B = w.xs((kind, b), level=("kind", "intervention"))
                    except KeyError:
                        continue
                    df = pd.DataFrame({"al": A[lang], "bl": B[lang], "ae": A["en"], "be": B["en"]}).dropna()
                    n = len(df)
                    if n < 20:
                        continue
                    al, bl, ae, be = (df[c].to_numpy() for c in ["al", "bl", "ae", "be"])
                    r_l = rho_rows(al[None], bl[None])[0]
                    r_e = rho_rows(ae[None], be[None])[0]
                    swap = rng.random((B_PERM, n)) < 0.5
                    null = (rho_rows(np.where(swap, ae, al), np.where(swap, be, bl))
                            - rho_rows(np.where(swap, al, ae), np.where(swap, bl, be)))
                    idx = rng.integers(0, n, (B_BOOT, n))
                    bl_r, be_r = rho_rows(al[idx], bl[idx]), rho_rows(ae[idx], be[idx])
                    ci = lambda v: np.nanpercentile(v, [2.5, 97.5])
                    rows.append({"pair": f"{a} | {b}", "primary": primary, "lang": lang, "kind": kind, "n": n,
                                 "rho_l": r_l, "rho_l_lo": ci(bl_r)[0], "rho_l_hi": ci(bl_r)[1],
                                 "rho_en": r_e, "rho_en_lo": ci(be_r)[0], "rho_en_hi": ci(be_r)[1],
                                 "diff": r_l - r_e, "diff_lo": ci(bl_r - be_r)[0], "diff_hi": ci(bl_r - be_r)[1],
                                 "p": perm_p(r_l - r_e, null[~np.isnan(null)])})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    pm = t.primary
    t.loc[pm, "p_holm"] = holm(t.loc[pm, "p"])
    t["sig_holm"] = t.p_holm < 0.05
    return t


def equal_tests(w: pd.DataFrame, all_langs, rng, b_perm: int = 5_000) -> pd.DataFrame:
    rows = []
    for primary, pairs in [(True, PRIMARY_PAIRS), (False, DESCRIPTIVE_PAIRS)]:
        for a, b in pairs:
            for kind in KINDS:
                try:
                    A = w.xs((kind, a), level=("kind", "intervention"))[all_langs]
                    B = w.xs((kind, b), level=("kind", "intervention"))[all_langs]
                except KeyError:
                    continue
                ok = A.notna().all(1) & B.notna().all(1)
                Av, Bv = A[ok].to_numpy().T, B[ok].to_numpy().T  # (L, n)
                L, n = Av.shape
                if n < 20:
                    continue
                obs = np.var(rho_rows(Av, Bv))
                perms = np.argsort(rng.random((b_perm, n, L)), axis=2)  # per item, a permutation of languages
                cols = np.arange(n)[None, :, None]
                Ap = Av.T[cols, perms].transpose(0, 2, 1).reshape(b_perm * L, n)
                Bp = Bv.T[cols, perms].transpose(0, 2, 1).reshape(b_perm * L, n)
                null = np.nanvar(rho_rows(Ap, Bp).reshape(b_perm, L), axis=1)
                rows.append({"pair": f"{a} | {b}", "primary": primary, "kind": kind, "n_items_all_langs": n,
                             **{f"rho_{l}": r for l, r in zip(all_langs, rho_rows(Av, Bv))}, "var_rho": obs,
                             "p": (1 + np.sum(null >= obs - 1e-12)) / (b_perm + 1)})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    t.loc[t.primary, "p_holm"] = holm(t.loc[t.primary, "p"])
    return t


def main(*args: str) -> None:
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    run_dirs = [a for a in args if "=" not in a]
    metric = opts.get("metric", "dlogp")
    sfx = "" if metric == "dlogp" else f"_{metric}"
    d = load(list(run_dirs))
    m = metrics(d["scores"])
    w = m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values=metric)
    langs = [l for l in lang_sort(m.lang) if l != "en"]
    rng = np.random.default_rng(20261207)
    out = Path(run_dirs[0]) / "analysis"
    pd.set_option("display.width", 250, "display.precision", 3)
    lv = level_tests(w, langs, rng)
    lv.to_csv(out / f"significance_levels{sfx}.csv", index=False)
    print(lv.to_string(index=False))
    ag = agreement_tests(w, langs, rng)
    ag.to_csv(out / f"significance_agreement{sfx}.csv", index=False)
    print(ag.to_string(index=False))
    eq = equal_tests(w, lang_sort(m.lang), rng)
    eq.to_csv(out / f"significance_equal{sfx}.csv", index=False)
    print(eq.to_string(index=False))
    print(f"wrote {out}/significance_*{sfx}.csv (metric {metric})")


if __name__ == "__main__":
    main(*sys.argv[1:])
