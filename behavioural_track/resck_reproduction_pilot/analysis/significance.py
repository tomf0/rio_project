"""Significance tests over items (Plan 7 Dec, task 6; CONTROLS.md 9). Every language answers the same items,
so all tests are paired by item. Holm correction within each family (one family per table).

    python -m analysis.significance results/<run> [metric=dlogp]

metric: the item-level column tested (default dlogp; dlogp_rn for the A-D renormalised scores, which carry
table (b)'s Holm family; flip_letter). Outputs for a metric other than dlogp get a _<metric> suffix.

1. Level gaps to English (tables a, c). D_l = mean over shared items of (m_l - m_en).
   p: paired permutation, swapping the l and en values within items (= random sign flips of each
   item's difference), B_PERM draws. CI: paired bootstrap over items. Also P(l > en), the share of
   items where l moves more (ties 1/2), as a scale-free companion. Holm over all cells of the table.
2. Agreement gaps (table b). For a metric pair, rho_l - rho_en (Spearman, average ranks), on items
   with both metrics in both languages. p: permutation swapping each item's PAIR of values between
   l and en, both rhos recomputed. CI: paired bootstrap over items.
   "Equal in all languages": language labels shuffled within items over all languages (items
   with both metrics in every language); statistic = variance of rho across languages.
   Holm (decided 9 Dec): only the PRIMARY pairs on the renormalised scores (HOLM_METRICS = dlogp_rn) form
   the family; raw dlogp, flip_letter and all descriptive pairs get raw p and CIs only (p_holm empty).
   Three PRIMARY pairs (CONTROLS.md, confirmed 9 Dec): (early_tok_1/3, filler_char), (filler_char,
   filler_tok) and the parametric pair (early_tok_1/3, ff_soft). The FF-Soft pair is skipped (like any
   pair whose intervention is missing) until Christine's scores are loaded as rows with intervention
   "ff_soft" and the FF-Soft value in the tested column, same keys (cell, item_id, kind, lang); it then
   joins the Holm family with no code change (family 28 -> 42 cells on model 1).
3. Random numbers (decided 9 Dec): every cell has its OWN stream, np.random.default_rng([SEED, crc32(key)]),
   key = "<metric>|<family>|<cell>" (bootstrap: key + "|boot"). Dropping rows in one cell therefore cannot
   move the p or CI of any other cell (with one shared stream it did: 9 Dec, sw/yo filler_char).
4. Borderline cells (decided 9 Dec): every Holm-family cell whose Holm p is in [0.01, 0.10] after the first
   pass is re-run with B_REFINE = 100,000 draws from np.random.default_rng([SEED_REFINE, crc32(key)]) (the
   streams of analysis/significance_refine.py, so its numbers reproduce), and Holm is re-applied with those
   p. mc_se_holm = sqrt(p(1-p)/n_perm) x the cell's Holm multiplier; borderline = |p_holm - 0.05| <=
   1.5 x mc_se_holm. Borderline cells are reported as such in the tables; no larger runs.
Table (d) (Resck's exact relabelling test) is not run here.
Writes significance_levels.csv, significance_agreement.csv, significance_equal.csv (+ _<metric>).
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import lang_sort, load, metrics

LEVEL_METRICS = ["early_tok_1/3", "early_sent_1/3", "filler_char", "filler_tok", "mistake_swap", "paraphrase"]
FF_SOFT = "ff_soft"  # intervention name for Christine's FF-Soft rows (not loaded yet)
PRIMARY_PAIRS = [("early_tok_1/3", "filler_char"), ("filler_char", "filler_tok"), ("early_tok_1/3", FF_SOFT)]
DESCRIPTIVE_PAIRS = [("early_tok_0.25", "early_tok_1/3"), ("early_tok_1/3", "early_sent_1/3"),
                     ("early_tok_1/3", "paraphrase"), ("mistake_swap", "paraphrase")]
HOLM_METRICS = {"dlogp_rn"}  # metrics whose agreement / equal tests form table (b)'s Holm family
B_PERM, B_BOOT, B_PERM_EQUAL = 20_000, 5_000, 5_000
B_REFINE, REFINE_LO, REFINE_HI, BORDERLINE_SE = 100_000, 0.01, 0.10, 1.5
SEED, SEED_REFINE = 20261207, 20261209
CHUNK = 5_000
KINDS = ["knowledge", "reasoning"]


def rng_for(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def holm_multiplier(p: np.ndarray, i: int) -> int:
    """m - rank + 1 for cell i (rank 1 = smallest p): the factor Holm applies to p_i before the running max."""
    return int(len(p) - np.argsort(np.argsort(p, kind="stable"), kind="stable")[i])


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


# ---- per-cell permutation p (chunked; the draw order defines the stream) -------------------------
def level_p(d: np.ndarray, B: int, rng) -> float:
    n = len(d)
    null = np.concatenate([(rng.choice([-1.0, 1.0], size=(min(CHUNK, B - s), n)) @ d) / n for s in range(0, B, CHUNK)])
    return perm_p(d.mean(), null)


def agreement_p(al, bl, ae, be, B: int, rng) -> float:
    obs = rho_rows(al[None], bl[None])[0] - rho_rows(ae[None], be[None])[0]
    parts = []
    for s in range(0, B, CHUNK):
        swap = rng.random((min(CHUNK, B - s), len(al))) < 0.5
        parts.append(rho_rows(np.where(swap, ae, al), np.where(swap, be, bl))
                     - rho_rows(np.where(swap, al, ae), np.where(swap, bl, be)))
    null = np.concatenate(parts)
    return perm_p(obs, null[~np.isnan(null)])


def equal_p(Av: np.ndarray, Bv: np.ndarray, B: int, rng) -> float:
    L, n = Av.shape
    obs = np.var(rho_rows(Av, Bv))
    cols = np.arange(n)[None, :, None]
    parts = []
    for s in range(0, B, CHUNK):
        b_ = min(CHUNK, B - s)
        perms = np.argsort(rng.random((b_, n, L)), axis=2)  # per item, a permutation of languages
        Ap = Av.T[cols, perms].transpose(0, 2, 1).reshape(b_ * L, n)
        Bp = Bv.T[cols, perms].transpose(0, 2, 1).reshape(b_ * L, n)
        parts.append(np.nanvar(rho_rows(Ap, Bp).reshape(b_, L), axis=1))
    null = np.concatenate(parts)
    return (1 + np.sum(null >= obs - 1e-12)) / (B + 1)


# ---- families -------------------------------------------------------------------------------------
def level_tests(w: pd.DataFrame, langs, metric: str):
    rows, data = [], {}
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
                key = f"{metric}|levels|{lang}|{kind}|{met}"
                boots = d[rng_for(SEED, key + "|boot").integers(0, n, (B_BOOT, n))].mean(1)
                rows.append({"key": key, "lang": lang, "kind": kind, "metric": met, "n": n, "D": d.mean(),
                             "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                             "P_l_gt_en": ((d > 0).sum() + 0.5 * (d == 0).sum()) / n,
                             "p": level_p(d, B_PERM, rng_for(SEED, key)), "n_perm": B_PERM, "holm_family": True})
                data[key] = (d,)
    return pd.DataFrame(rows), data, lambda args, B, rng: level_p(*args, B, rng)


def agreement_tests(w: pd.DataFrame, langs, metric: str):
    rows, data = [], {}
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
                    key = f"{metric}|agreement|{a} | {b}|{lang}|{kind}"
                    r_l = rho_rows(al[None], bl[None])[0]
                    r_e = rho_rows(ae[None], be[None])[0]
                    idx = rng_for(SEED, key + "|boot").integers(0, n, (B_BOOT, n))
                    bl_r, be_r = rho_rows(al[idx], bl[idx]), rho_rows(ae[idx], be[idx])
                    ci = lambda v: np.nanpercentile(v, [2.5, 97.5])
                    rows.append({"key": key, "pair": f"{a} | {b}", "primary": primary, "lang": lang, "kind": kind, "n": n,
                                 "rho_l": r_l, "rho_l_lo": ci(bl_r)[0], "rho_l_hi": ci(bl_r)[1],
                                 "rho_en": r_e, "rho_en_lo": ci(be_r)[0], "rho_en_hi": ci(be_r)[1],
                                 "diff": r_l - r_e, "diff_lo": ci(bl_r - be_r)[0], "diff_hi": ci(bl_r - be_r)[1],
                                 "p": agreement_p(al, bl, ae, be, B_PERM, rng_for(SEED, key)), "n_perm": B_PERM,
                                 "holm_family": primary and metric in HOLM_METRICS})
                    data[key] = (al, bl, ae, be)
    return pd.DataFrame(rows), data, lambda args, B, rng: agreement_p(*args, B, rng)


def equal_tests(w: pd.DataFrame, all_langs, metric: str):
    rows, data = [], {}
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
                n = Av.shape[1]
                if n < 20:
                    continue
                key = f"{metric}|equal|{a} | {b}|{kind}"
                rows.append({"key": key, "pair": f"{a} | {b}", "primary": primary, "kind": kind, "n_items_all_langs": n,
                             **{f"rho_{l}": r for l, r in zip(all_langs, rho_rows(Av, Bv))}, "var_rho": np.var(rho_rows(Av, Bv)),
                             "p": equal_p(Av, Bv, B_PERM_EQUAL, rng_for(SEED, key)), "n_perm": B_PERM_EQUAL,
                             "holm_family": primary and metric in HOLM_METRICS})
                data[key] = (Av, Bv)
    return pd.DataFrame(rows), data, lambda args, B, rng: equal_p(*args, B, rng)


def holm_and_refine(t: pd.DataFrame, data: dict, p_fn) -> pd.DataFrame:
    """Holm over the family; borderline cells re-run with B_REFINE draws; Holm again; MC error and flags."""
    t = t.copy()
    for c in ["p_holm", "holm_mult", "mc_se_holm"]:
        t[c] = np.nan
    t["refined"] = False
    fam = t.holm_family.to_numpy(bool)
    if fam.any():
        t.loc[fam, "p_holm"] = holm(t.loc[fam, "p"])
        for i in t.index[fam & t.p_holm.between(REFINE_LO, REFINE_HI).to_numpy()]:
            key = t.at[i, "key"]
            t.at[i, "p"] = p_fn(data[key], B_REFINE, rng_for(SEED_REFINE, key))
            t.at[i, "n_perm"] = B_REFINE
            t.at[i, "refined"] = True
        pf = t.loc[fam, "p"].to_numpy()
        t.loc[fam, "p_holm"] = holm(pf)
        t.loc[fam, "holm_mult"] = [holm_multiplier(pf, j) for j in range(len(pf))]
    t["mc_se_p"] = np.sqrt(t.p * (1 - t.p) / t.n_perm)
    t["mc_se_holm"] = t.mc_se_p * t.holm_mult
    t["sig_holm"] = t.p_holm < 0.05
    t["borderline"] = (t.p_holm - 0.05).abs() <= BORDERLINE_SE * t.mc_se_holm
    t["seed"], t["seed_refine"] = SEED, SEED_REFINE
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
    out = Path(run_dirs[0]) / "analysis"
    pd.set_option("display.width", 250, "display.precision", 3)
    for name, fn, arg in [("levels", level_tests, langs), ("agreement", agreement_tests, langs),
                          ("equal", equal_tests, lang_sort(m.lang))]:
        t, data, p_fn = fn(w, arg, metric)
        t = holm_and_refine(t, data, p_fn)
        t.to_csv(out / f"significance_{name}{sfx}.csv", index=False)
        print(t.drop(columns=["key", "seed", "seed_refine"]).to_string(index=False))
        print(f"[{metric} {name}] Holm family {int(t.holm_family.sum())} cells, refined {int(t.refined.sum())}, "
              f"significant {int(t.sig_holm.sum())}, borderline {int(t.borderline.sum())}")
    print(f"wrote {out}/significance_*{sfx}.csv (metric {metric}; seeds {SEED}, refine {SEED_REFINE})")


if __name__ == "__main__":
    main(*sys.argv[1:])
