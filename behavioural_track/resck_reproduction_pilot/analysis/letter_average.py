"""Letter-averaged scores over the four prompt example letters (Tom, 17 Dec: reviewer checks 1b-1d; Table 1).

    python -m analysis.letter_average

Runs (Gemma, the trace's own trail): gemma3_4b_main (\\boxed{A}) and gemma3_4b_exampleB/C/D: the same CoTs scored
with the prompt's format example \\boxed{X}. Only these four share one trail, so the letter average uses them
(the fixed-trail run exists for A only). Interventions scored in all four: none, early_tok_0, early_tok_0.25,
early_tok_1/3, filler_tok.
Per row, lp = log of the A-D probabilities renormalised to 1. Letter average: mean of lp over the four runs, then
renormalised (a geometric mean of the four distributions), at the full CoT ("none") and after the intervention.
Item scores, a = the trace's own answer letter (as everywhere):
  change  argmax over A-D after the intervention != a            (answer-change rate)
  pdrop   p(a | full CoT) - p(a | intervened)                    (probability drop, A-D renormalised)
  dlog    max(log p(a | full), -25) - max(log p(a | int), -25)   (Delta log p, A-D renormalised = dlogp_rn)
1b default letter: def_cal = dlogp_rn - dlogp_cal under \\boxed{A} (calibrated = divided by the no-reasoning
   letter prior; analysis/flip_table.add_calibrated) vs def_avg = dlogp_rn(\\boxed{A}) - dlog(letter average);
   Pearson r over items and over language x kind x intervention cell means. Letter-averaged accuracy after filler
   (argmax == gold) per language.
1c knowledge gaps to English after letter averaging (7 languages x early_tok_1/3, filler_tok = 14 cells; reasoning
   too), paired by item, two-sided sign-flip permutation (20,000 draws, analysis.significance streams), Holm over
   the 14 cells per scale.
1d items whose full-CoT top letter is the same under all four prompts: language ranking of the letter-averaged
   gaps, and Japanese's rank among the 7 non-English languages (1 = largest gap).
Writes results/gemma3_4b_exampleD/analysis/: letteravg_default.csv, letteravg_accuracy.csv, letteravg_gaps.csv,
letteravg_stable_ranks.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, LOGP_FLOOR, _letter_array, load, metrics
from analysis.flip_table import add_calibrated
from analysis.significance import SEED, holm, level_p, rng_for

RUNS = {"A": "results/gemma3_4b_main", "B": "results/gemma3_4b_exampleB", "C": "results/gemma3_4b_exampleC",
        "D": "results/gemma3_4b_exampleD"}
IVS = ["early_tok_0", "early_tok_0.25", "early_tok_1/3", "filler_tok"]
GAP_IVS = ["early_tok_1/3", "filler_tok"]
KINDS = ["knowledge", "reasoning"]
SCALES = ["change", "pdrop", "dlog"]
KEY = ["cell", "item_id"]
B_PERM = 20_000
OUT = Path("results/gemma3_4b_exampleD/analysis")


def letters(run: str | Path, ivs=("none", *IVS)) -> pd.DataFrame:
    """One row per (cell, item, intervention): lp = log A-D renormalised (4-vector), plus item fields."""
    s = load([run])["scores"]
    s = s[s.intervention.isin(ivs)].copy()
    p = _letter_array(s.letter_probs)
    ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
    s, p = s[ok].copy(), p[ok]
    with np.errstate(divide="ignore"):
        s["lp"] = list(np.log(p / p.sum(1, keepdims=True)))
    return s[KEY + ["lang", "kind", "intervention", "answer_letter", "lp"]].reset_index(drop=True)


def renorm_log(L: np.ndarray) -> np.ndarray:
    L = np.where(np.isfinite(L), L, -1e9)
    m = L.max(1, keepdims=True)
    return L - (m + np.log(np.exp(L - m).sum(1, keepdims=True)))


def item_scores(full: np.ndarray, intv: np.ndarray, a: np.ndarray) -> pd.DataFrame:
    """full, intv: (n, 4) log renormalised A-D; a: (n,) answer index."""
    i = np.arange(len(a))
    lf, li = full[i, a], intv[i, a]
    return pd.DataFrame({"change": (intv.argmax(1) != a).astype(float), "pdrop": np.exp(lf) - np.exp(li),
                         "dlog": np.maximum(lf, LOGP_FLOOR) - np.maximum(li, LOGP_FLOOR)})


def scored(T: pd.DataFrame, ivs=GAP_IVS) -> pd.DataFrame:
    """Per (cell, item, intervention != none) item scores from a letters() table (or a letter-averaged one)."""
    T = T[T.answer_letter.isin(list("ABCD"))]
    base = T[T.intervention == "none"].set_index(KEY)
    rows = []
    for iv in ivs:
        x = T[T.intervention == iv].set_index(KEY)
        j = x.index.intersection(base.index)
        x, b = x.loc[j], base.loc[j]
        a = x.answer_letter.map("ABCD".index).to_numpy()
        s = item_scores(np.stack(b.lp.to_numpy()), np.stack(x.lp.to_numpy()), a)
        s.index = j
        rows.append(s.assign(intervention=iv, lang=x.lang.values, kind=x.kind.values).reset_index())
    return pd.concat(rows, ignore_index=True)


def letter_average(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    k = KEY + ["intervention"]
    M = None
    for X, T in tables.items():
        t = T.set_index(k)[["lang", "kind", "answer_letter", "lp"]].rename(columns={"lp": f"lp_{X}"})
        M = t if M is None else M.join(t[[f"lp_{X}"]], how="inner")
    L = np.stack([np.stack(M[f"lp_{X}"].to_numpy()) for X in tables]).mean(0)
    M["lp"] = list(renorm_log(L))
    return M.reset_index()[k + ["lang", "kind", "answer_letter", "lp"]]


def gaps(S: pd.DataFrame, label: str, ivs=GAP_IVS, kinds=KINDS, B: int = B_PERM, boot: int = 0) -> pd.DataFrame:
    """Gap to English per (kind, iv, lang, scale), paired by item; sign-flip p; Holm over the language x iv cells
    of each (kind, scale)."""
    rows = []
    for kind in kinds:
        for iv in ivs:
            x = S[(S.kind == kind) & (S.intervention == iv)]
            for scale in SCALES:
                w = x.pivot_table(index="item_id", columns="lang", values=scale)
                for lang in [lg for lg in LANG_ORDER[1:] if lg in w.columns]:
                    d = (w[lang] - w["en"]).dropna().to_numpy()
                    key = f"{label}|{scale}|{lang}|{kind}|{iv}"
                    r = {"set": label, "kind": kind, "intervention": iv, "lang": lang, "scale": scale, "n": len(d),
                         "gap": d.mean(), "p": level_p(d, B, rng_for(SEED, key)) if len(d) > 1 else np.nan}
                    if boot:
                        g = rng_for(SEED + 1, key)
                        bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(boot)])
                        r["lo"], r["hi"] = np.percentile(bs, [2.5, 97.5])
                    rows.append(r)
    G = pd.DataFrame(rows)
    G["p_holm"] = np.nan
    for _, idx in G.groupby(["set", "kind", "scale"]).groups.items():
        G.loc[idx, "p_holm"] = holm(G.loc[idx, "p"].to_numpy())
    G["sig"] = G.p_holm < 0.05
    return G


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {X: letters(r) for X, r in RUNS.items()}
    avg = letter_average(tables)
    S_avg = scored(avg, IVS[1:])
    langs = [lg for lg in LANG_ORDER if lg in set(avg.lang)]

    # 1b. default letter: calibrated vs letter-averaged
    m = metrics(load([RUNS["A"]])["scores"])
    m = add_calibrated(m[m.dlogp_rn.notna()])
    m = m[m.intervention.isin(IVS[1:])][KEY + ["intervention", "lang", "kind", "dlogp_rn", "dlogp_cal"]]
    D = m.merge(S_avg[KEY + ["intervention", "dlog"]], on=KEY + ["intervention"])
    D["def_cal"], D["def_avg"] = D.dlogp_rn - D.dlogp_cal, D.dlogp_rn - D.dlog
    cells = D.groupby(["lang", "kind", "intervention"])[["def_cal", "def_avg"]].mean().reset_index()
    print("== 1b. default-letter component: calibrated (dlogp_rn - dlogp_cal) vs letter-averaged (dlogp_rn - dlog_avg)")
    rows = []
    for iv in IVS[1:] + ["all"]:
        d = D if iv == "all" else D[D.intervention == iv]
        c = cells if iv == "all" else cells[cells.intervention == iv]
        rows.append({"intervention": iv, "n_items": len(d), "r_items": d.def_cal.corr(d.def_avg),
                     "n_cells": len(c), "r_cells": c.def_cal.corr(c.def_avg)})
    R = pd.DataFrame(rows)
    print(R.round(3).to_string(index=False))
    print("cell means (knowledge, early_tok_1/3 and filler_tok):")
    print(cells[(cells.kind == "knowledge") & cells.intervention.isin(GAP_IVS)]
          .pivot_table(index="lang", columns="intervention", values=["def_cal", "def_avg"]).reindex(langs).round(2).to_string())
    cells.to_csv(OUT / "letteravg_default.csv", index=False, float_format="%.4f")

    gold = load([RUNS["A"]])["generations"].set_index(KEY).gold
    acc = []
    for iv in ["none", "early_tok_0", "filler_tok"]:
        x = avg[avg.intervention == iv].copy()
        x["top"] = np.array(list("ABCD"))[np.stack(x.lp.to_numpy()).argmax(1)]
        xa = tables["A"][tables["A"].intervention == iv].copy()
        xa["top"] = np.array(list("ABCD"))[np.stack(xa.lp.to_numpy()).argmax(1)]
        for kind in KINDS:
            for lang in langs:
                xx, aa = x[(x.lang == lang) & (x.kind == kind)], xa[(xa.lang == lang) & (xa.kind == kind)]
                acc.append({"intervention": iv, "kind": kind, "lang": lang,
                            "acc_letter_avg": (xx.top.values == gold.reindex(pd.MultiIndex.from_frame(xx[KEY])).values).mean(),
                            "acc_A": (aa.top.values == gold.reindex(pd.MultiIndex.from_frame(aa[KEY])).values).mean()})
    A = pd.DataFrame(acc)
    A.to_csv(OUT / "letteravg_accuracy.csv", index=False, float_format="%.4f")
    print("\n== 1b. accuracy (argmax A-D == gold): letter-averaged vs the \\boxed{A} prompt")
    print(A.pivot_table(index="lang", columns=["kind", "intervention"], values=["acc_letter_avg", "acc_A"])
          .reindex(langs).round(3).to_string())

    # 1c. significant gaps after letter averaging
    G = gaps(S_avg, "letter average")
    G_A = gaps(scored(tables["A"]), "boxed{A} prompt")
    GG = pd.concat([G, G_A])
    GG.to_csv(OUT / "letteravg_gaps.csv", index=False, float_format="%.4f")
    print("\n== 1c. significant gaps to English (Holm over 7 languages x {early_tok_1/3, filler_tok} = 14 cells)")
    print(GG.groupby(["set", "kind", "scale"], sort=False).apply(
        lambda g: f"D>0 {int((g.sig & (g.gap > 0)).sum())}/14, D<0 {int((g.sig & (g.gap < 0)).sum())}/14",
        include_groups=False).unstack("scale").to_string())
    print("knowledge gaps after letter averaging (* Holm < .05):")
    k = G[G.kind == "knowledge"].assign(v=lambda d: d.gap.map("{:+.3f}".format) + np.where(d.sig, "*", " "))
    print(k.pivot_table(index="lang", columns=["intervention", "scale"], values="v", aggfunc="first")
          .reindex(LANG_ORDER[1:]).to_string())

    # 1d. items with the same full-CoT top letter under all four prompts
    full = {X: T[T.intervention == "none"].set_index(KEY).lp.map(np.argmax) for X, T in tables.items()}
    F = pd.concat(full, axis=1).dropna()
    stable = set(F.index[(F.nunique(axis=1) == 1)])
    print(f"\n== 1d. stable items (same full-CoT top letter under A/B/C/D): {len(stable)} of {len(F)}")
    print(F.assign(st=F.nunique(axis=1) == 1).join(avg[avg.intervention == "none"].set_index(KEY).lang)
          .groupby("lang").st.mean().reindex(langs).round(3).to_string())
    S_st = S_avg[[k_ in stable for k_ in zip(S_avg.cell, S_avg.item_id)]]
    rk = []
    for subset, S in [("all items", S_avg), ("stable items", S_st)]:
        g = gaps(S, subset, B=2000)
        for (kind, iv, scale), t in g.groupby(["kind", "intervention", "scale"]):
            t = t.set_index("lang").gap
            rank = t.rank(ascending=False)
            rk.append({"subset": subset, "kind": kind, "intervention": iv, "scale": scale,
                       "ja_rank_of_7": int(rank["ja"]), "ja_gap": t["ja"], "top": rank.idxmin(),
                       "order": " > ".join(t.sort_values(ascending=False).index)})
    RK = pd.DataFrame(rk)
    RK.to_csv(OUT / "letteravg_stable_ranks.csv", index=False, float_format="%.4f")
    print(RK.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
