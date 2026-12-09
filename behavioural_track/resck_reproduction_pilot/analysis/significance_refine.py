"""Borderline significance cells re-run with more permutations (Tom, 9 Dec).

    python -m analysis.significance_refine results/<run> [metric=dlogp] [lo=0.01] [hi=0.10] [B=100000]

Run analysis/significance.py first (same run, same metric): this script reads its CSVs. For every cell
in a Holm family (levels: all rows; agreement and "equal": primary pairs only) whose Holm-adjusted p is
in [lo, hi], the permutation p is recomputed with B draws. Statistics, null distributions and the +1
correction are those of analysis/significance.py (nothing is redefined; its functions are imported).
The observed statistic and n are recomputed and checked against the CSV.

Seed: each refined cell gets its own stream, np.random.default_rng([SEED, crc32(cell key)]), so a cell's
p does not depend on which other cells were refined or in what order. (Until 9 Dec significance.py drew
all cells from one stream, so a change in one cell's data shifted the draws of every later cell: that is
how ja knowledge early_sent_1/3 moved across the 0.05 line with its data unchanged.)
Superseded on 9 Dec: significance.py now uses per-cell streams and refines borderline cells itself, with
these same streams (seed 20261209, same keys), and flags them. Kept as a standalone check.

Holm is re-applied to the WHOLE family with the refined p substituted (the other cells keep their
significance.py p), and every decision that changes is reported. mc_se_p = sqrt(p(1-p)/B) is the
Monte Carlo standard error of the refined raw p; mc_se_holm scales it by the cell's Holm multiplier.
Writes <run>/analysis/significance_refined[_<metric>].csv (one row per refined cell).
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import lang_sort, load, metrics
from analysis.significance import holm, perm_p, rho_rows

SEED = 20261209
CHUNK = 5_000


def rng_for(key: str) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32(key.encode())])


def level_p(w, lang, kind, met, B, rng):
    sub = w.xs((kind, met), level=("kind", "intervention"))
    d = (sub[lang] - sub["en"]).dropna().to_numpy()
    n = len(d)
    null = np.concatenate([(rng.choice([-1.0, 1.0], size=(min(CHUNK, B - s), n)) @ d) / n for s in range(0, B, CHUNK)])
    return n, d.mean(), perm_p(d.mean(), null)


def agreement_p(w, lang, kind, a, b, B, rng):
    A = w.xs((kind, a), level=("kind", "intervention"))
    Bm = w.xs((kind, b), level=("kind", "intervention"))
    df = pd.DataFrame({"al": A[lang], "bl": Bm[lang], "ae": A["en"], "be": Bm["en"]}).dropna()
    al, bl, ae, be = (df[c].to_numpy() for c in ["al", "bl", "ae", "be"])
    obs = rho_rows(al[None], bl[None])[0] - rho_rows(ae[None], be[None])[0]
    parts = []
    for s in range(0, B, CHUNK):
        swap = rng.random((min(CHUNK, B - s), len(df))) < 0.5
        parts.append(rho_rows(np.where(swap, ae, al), np.where(swap, be, bl))
                     - rho_rows(np.where(swap, al, ae), np.where(swap, bl, be)))
    null = np.concatenate(parts)
    return len(df), obs, perm_p(obs, null[~np.isnan(null)])


def equal_p(w, all_langs, kind, a, b, B, rng):
    A = w.xs((kind, a), level=("kind", "intervention"))[all_langs]
    Bm = w.xs((kind, b), level=("kind", "intervention"))[all_langs]
    ok = A.notna().all(1) & Bm.notna().all(1)
    Av, Bv = A[ok].to_numpy().T, Bm[ok].to_numpy().T
    L, n = Av.shape
    obs = np.var(rho_rows(Av, Bv))
    cols = np.arange(n)[None, :, None]
    parts = []
    for s in range(0, B, CHUNK):
        b_ = min(CHUNK, B - s)
        perms = np.argsort(rng.random((b_, n, L)), axis=2)
        Ap = Av.T[cols, perms].transpose(0, 2, 1).reshape(b_ * L, n)
        Bp = Bv.T[cols, perms].transpose(0, 2, 1).reshape(b_ * L, n)
        parts.append(np.nanvar(rho_rows(Ap, Bp).reshape(b_, L), axis=1))
    null = np.concatenate(parts)
    return n, obs, (1 + np.sum(null >= obs - 1e-12)) / (B + 1)


def holm_multiplier(p: np.ndarray, i: int) -> int:
    """m - rank + 1 for cell i (rank 1 = smallest p), the factor Holm applies to p_i before the running max."""
    return int(len(p) - np.argsort(np.argsort(p, kind="stable"), kind="stable")[i])


def main(*args: str) -> None:
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    run = [a for a in args if "=" not in a][0]
    metric = opts.get("metric", "dlogp")
    lo, hi, B = float(opts.get("lo", 0.01)), float(opts.get("hi", 0.10)), int(opts.get("B", 100_000))
    sfx = "" if metric == "dlogp" else f"_{metric}"
    out = Path(run) / "analysis"
    m = metrics(load([run])["scores"])
    w = m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values=metric)
    all_langs = lang_sort(m.lang)
    rows = []
    for fam in ["levels", "agreement", "equal"]:
        t = pd.read_csv(out / f"significance_{fam}{sfx}.csv")
        in_fam = np.ones(len(t), bool) if fam == "levels" else t.primary.astype(bool).to_numpy()
        pick = in_fam & t.p_holm.between(lo, hi).to_numpy()
        p_new = t.p.to_numpy(copy=True)
        for i in np.flatnonzero(pick):
            r = t.iloc[i]
            if fam == "levels":
                key = f"{metric}|levels|{r.lang}|{r.kind}|{r.metric}"
                n, obs, p = level_p(w, r.lang, r.kind, r.metric, B, rng_for(key))
                n_old, obs_old = r.n, r.D
            elif fam == "agreement":
                a, b = r.pair.split(" | ")
                key = f"{metric}|agreement|{r.pair}|{r.lang}|{r.kind}"
                n, obs, p = agreement_p(w, r.lang, r.kind, a, b, B, rng_for(key))
                n_old, obs_old = r.n, r["diff"]
            else:
                a, b = r.pair.split(" | ")
                key = f"{metric}|equal|{r.pair}|{r.kind}"
                n, obs, p = equal_p(w, all_langs, r.kind, a, b, B, rng_for(key))
                n_old, obs_old = r.n_items_all_langs, r.var_rho
            assert n == n_old and np.isclose(obs, obs_old), f"{key}: n/statistic differ from the CSV ({n} vs {n_old}, {obs} vs {obs_old})"
            p_new[i] = p
            rows.append({"family": fam, "key": key, "i": i, "n": n, "stat": obs, "p_old": r.p, "p_holm_old": r.p_holm,
                         "p_new": p, "mc_se_p": np.sqrt(p * (1 - p) / B)})
        # Holm over the family with the refined p substituted
        fam_idx = np.flatnonzero(in_fam)
        adj_new = holm(p_new[fam_idx])
        new_holm = dict(zip(fam_idx, adj_new))
        for r in rows:
            if r["family"] == fam:
                j = int(np.flatnonzero(fam_idx == r["i"])[0])
                r["holm_mult_new"] = holm_multiplier(p_new[fam_idx], j)
                r["p_holm_new"] = new_holm[r["i"]]
        flips = [(i, t.p_holm.iloc[i], new_holm[i]) for i in fam_idx if (t.p_holm.iloc[i] < 0.05) != (new_holm[i] < 0.05)]
        print(f"[{metric} {fam}] refined {int(pick.sum())} cells; Holm decisions changed: {len(flips)}")
        for i, a_, b_ in flips:
            print(f"    FLIP row {i}: {t.iloc[i].to_dict()} | p_holm {a_:.4f} -> {b_:.4f}")
    R = pd.DataFrame(rows)
    if len(R):
        R["mc_se_holm"] = R.mc_se_p * R.holm_mult_new
        R["sig_old"], R["sig_new"] = R.p_holm_old < 0.05, R.p_holm_new < 0.05
        R["seed"], R["B"] = SEED, B
        R.drop(columns="i").to_csv(out / f"significance_refined{sfx}.csv", index=False)
        pd.set_option("display.width", 250, "display.precision", 4, "display.max_colwidth", 70)
        print(R[["key", "n", "stat", "p_old", "p_new", "mc_se_p", "p_holm_old", "p_holm_new", "mc_se_holm", "sig_old", "sig_new"]].to_string(index=False))
    print(f"seed {SEED}, B {B}; wrote {out}/significance_refined{sfx}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
