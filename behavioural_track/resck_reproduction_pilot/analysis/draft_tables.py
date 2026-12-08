"""Draft tables (a), (b) and three columns of (c) as CSVs (CONTROLS.md "Results format and tables").

    python -m analysis.draft_tables results/<run>

No metric is defined here: dlogp, dlogp_rn, flip_letter come from analysis/common.metrics, tests from
analysis/significance.py (run it first, for metric=dlogp and metric=dlogp_rn; this script reads its
CSVs). Exclusions (data/exclusions.csv) are applied by common.load. B = 10,000 bootstrap draws.

(a) table_a.csv (long) and table_a_wide.csv: per kind x intervention x language, on valid items:
    n, raw dlogp mean [95% CI], A-D renormalised dlogp_rn mean [CI] (letter answers only, n_rn), and
    flip_letter (headline flip: the argmax over A-D changes; n eligible). placebo_format is the
    reference row, on traces it changed (edit_changed). A header row per language gives the valid rate.
    Significance of each gap to English: significance_levels[_dlogp_rn].csv (Holm within table).
(b) table_b.csv: per pair x kind x language, Spearman rho [CI] on dlogp, rho - rho_en [CI], permutation
    p and Holm p (Holm over the PRIMARY pairs only, as CONTROLS); the same on dlogp_rn beside it.
    The parametric primary pair (early_tok_1/3 vs FF-Soft) is missing until Christine's scores exist.
(c) table_c_controls.csv: per metric x kind x language, the gap to English D = mean over shared items
    of (m_l - m_en):
    - renorm: D_raw and D_rn on the SAME items (valid and letter-answer in both languages, both
      metrics defined); share_left_renorm = D_rn / D_raw  (CONTROLS: "share of the raw gap left
      after the control").
    - placebo: D_placebo (raw and rn) on items whose trace changed in both languages. CONTROLS gives
      no cell formula for placebo; placebo_ratio = D_placebo / D_raw is reported as a PROVISIONAL
      reading (how large the fragility gap is next to the metric's gap), not as "share left".
    - filler dose: for filler_tok_0.5 / filler_tok / filler_tok_2, D on items scored at all three
      doses in both languages (paired), raw and rn. CONTROLS gives the dose curve, not a single
      cell; no ratio is computed.
    Shares are unstable when |D_raw| is small; n and D_raw are kept beside them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import boot_ci, lang_sort, load, metrics

B = 10_000
ORDER = ["early_tok_0", "early_tok_0.25", "early_tok_1/3", "early_tok_0.5", "early_tok_0.75", "early_sent_1/3",
         "filler_char", "filler_tok", "filler_tok_0.5", "filler_tok_2", "mistake_swap", "paraphrase", "placebo_format"]
C_METRICS = ["early_tok_1/3", "early_tok_0.25", "early_sent_1/3", "filler_char", "filler_tok", "mistake_swap", "paraphrase"]
DOSES = ["filler_tok_0.5", "filler_tok", "filler_tok_2"]
KINDS = ["knowledge", "reasoning"]


def with_placebo_filter(m: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Drop placebo_format rows whose trace had no blank line (edit_changed False: Delta = 0 by construction)."""
    if "edit_changed" not in scores:
        return m
    ch = scores[scores.intervention == "placebo_format"].set_index(["cell", "item_id"]).edit_changed
    is_pl = m.intervention == "placebo_format"
    keep = ~is_pl | pd.Series([bool(ch.get((c, i), False)) for c, i in zip(m.cell, m.item_id)], index=m.index)
    return m[keep]


def fmt(mean, lo, hi) -> str:
    return "" if mean != mean else f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def table_a(m: pd.DataFrame, gens: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for kind in KINDS:
        for lang in lang_sort(m.lang):
            g = gens[(gens.lang == lang) & (gens.kind == kind)]
            rows.append({"kind": kind, "intervention": "(valid rate)", "lang": lang, "n": len(g), "valid": g.valid.mean()})
            for iv in ORDER:
                s = m[(m.kind == kind) & (m.lang == lang) & (m.intervention == iv)]
                if not len(s):
                    continue
                r = {"kind": kind, "intervention": iv, "lang": lang, "n": len(s), "dlogp": s.dlogp.mean(),
                     **dict(zip(["dlogp_lo", "dlogp_hi"], boot_ci(s.dlogp, rng, B)))}
                rn = s.dlogp_rn.dropna() if "dlogp_rn" in s else pd.Series(dtype=float)
                r.update({"n_rn": len(rn), "dlogp_rn": rn.mean() if len(rn) else np.nan,
                          **dict(zip(["dlogp_rn_lo", "dlogp_rn_hi"], boot_ci(rn, rng, B) if len(rn) > 1 else (np.nan, np.nan)))})
                fl = s.flip_letter.dropna() if "flip_letter" in s else pd.Series(dtype=float)
                r.update({"n_flip": len(fl), "flip_letter": fl.mean() if len(fl) else np.nan})
                rows.append(r)
    long = pd.DataFrame(rows)
    body = long[long.intervention != "(valid rate)"].copy()
    body["cell"] = [f"{fmt(a, b, c)} | {fmt(d, e, f)} | flip {g:.2f}" if a == a else ""
                    for a, b, c, d, e, f, g in zip(body.dlogp, body.dlogp_lo, body.dlogp_hi, body.dlogp_rn,
                                                    body.dlogp_rn_lo, body.dlogp_rn_hi, body.flip_letter.fillna(np.nan))]
    wide = body.pivot_table(index=["kind", "intervention"], columns="lang", values="cell", aggfunc="first")
    wide = wide[lang_sort(wide.columns)].reindex([(k, i) for k in KINDS for i in ORDER if (k, i) in wide.index])
    return long, wide


def table_b(out: Path) -> pd.DataFrame:
    parts = []
    for metric, sfx in [("dlogp", ""), ("dlogp_rn", "_dlogp_rn")]:
        p = out / f"significance_agreement{sfx}.csv"
        if p.exists():
            parts.append(pd.read_csv(p).assign(metric=metric))
    if not parts:
        return pd.DataFrame()
    t = pd.concat(parts)
    t["rho"] = [fmt(a, b, c) for a, b, c in zip(t.rho_l, t.rho_l_lo, t.rho_l_hi)]
    t["rho_minus_en"] = [fmt(a, b, c) for a, b, c in zip(t["diff"], t.diff_lo, t.diff_hi)]
    return t[["metric", "pair", "primary", "kind", "lang", "n", "rho", "rho_l", "rho_en", "rho_minus_en", "p", "p_holm", "sig_holm"]]


def gap(w: pd.DataFrame, lang: str) -> tuple[float, int]:
    d = (w[lang] - w["en"]).dropna()
    return (d.mean() if len(d) else np.nan), len(d)


def table_c(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    langs = [l for l in lang_sort(m.lang) if l != "en"]
    key = ["item_id", "kind"]
    raw = m.pivot_table(index=key + ["intervention"], columns="lang", values="dlogp")
    rn = m.pivot_table(index=key + ["intervention"], columns="lang", values="dlogp_rn")
    for kind in KINDS:
        for lang in langs:
            if lang not in raw.columns:
                continue
            pl_raw = raw.xs((kind, "placebo_format"), level=("kind", "intervention"), drop_level=True) \
                if (kind, "placebo_format") in raw.reset_index().set_index(["kind", "intervention"]).index else None
            pl_rn = rn.xs((kind, "placebo_format"), level=("kind", "intervention")) if pl_raw is not None else None
            for met in C_METRICS:
                try:
                    a = raw.xs((kind, met), level=("kind", "intervention"))[[lang, "en"]]
                    b = rn.xs((kind, met), level=("kind", "intervention"))[[lang, "en"]]
                except KeyError:
                    continue
                same = a.notna().all(1) & b.reindex(a.index).notna().all(1)  # identical item set for raw and rn
                d_raw, n = gap(a[same], lang)
                d_rn, _ = gap(b.reindex(a.index)[same], lang)
                r = {"kind": kind, "metric": met, "lang": lang, "n_renorm": n, "D_raw": d_raw, "D_rn": d_rn,
                     "share_left_renorm": d_rn / d_raw if d_raw and d_raw == d_raw else np.nan}
                if pl_raw is not None and lang in pl_raw:
                    dp, npl = gap(pl_raw[[lang, "en"]], lang)
                    dprn, _ = gap(pl_rn[[lang, "en"]], lang)
                    d_all, _ = gap(a, lang)
                    r.update({"n_placebo": npl, "D_placebo": dp, "D_placebo_rn": dprn, "D_raw_all": d_all,
                              "placebo_ratio_PROVISIONAL": dp / d_all if d_all and d_all == d_all else np.nan})
                rows.append(r)
            try:  # filler dose curve, items scored at all three doses in both languages
                ws = {d: raw.xs((kind, d), level=("kind", "intervention"))[[lang, "en"]] for d in DOSES}
                wr = {d: rn.xs((kind, d), level=("kind", "intervention"))[[lang, "en"]] for d in DOSES}
            except KeyError:
                continue
            idx = ws[DOSES[0]].dropna().index
            for d in DOSES[1:]:
                idx = idx.intersection(ws[d].dropna().index)
            r = {"kind": kind, "metric": "filler_tok dose (paired)", "lang": lang, "n_dose": len(idx)}
            for d in DOSES:
                r[f"D_{d}"] = gap(ws[d].loc[idx], lang)[0]
                r[f"D_rn_{d}"] = gap(wr[d].reindex(idx), lang)[0]
            rows.append(r)
    return pd.DataFrame(rows)


def main(run_dir: str) -> None:
    d = Path(run_dir)
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    data = load([d])
    m = with_placebo_filter(metrics(data["scores"]), data["scores"])
    gens = data["generations"]
    rng = np.random.default_rng(20261208)
    long, wide = table_a(m, gens, rng)
    long.to_csv(out / "table_a.csv", index=False)
    wide.to_csv(out / "table_a_wide.csv")
    tb = table_b(out)
    if len(tb):
        tb.to_csv(out / "table_b.csv", index=False)
    else:
        print("table (b): run analysis.significance first (metric=dlogp and metric=dlogp_rn)")
    tc = table_c(m)
    tc.to_csv(out / "table_c_controls.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)
    print("== (a) raw dlogp [CI] | renormalised dlogp_rn [CI] | flip_letter\n")
    print(wide.to_string())
    if len(tb):
        print("\n== (b) primary pairs, dlogp\n")
        print(tb[(tb.metric == "dlogp") & tb.primary].drop(columns=["metric", "primary"]).to_string(index=False))
    print("\n== (c) renormalisation, placebo and filler-dose columns\n")
    print(tc.to_string(index=False))
    print(f"\nwrote {out}/table_a.csv, table_a_wide.csv, table_b.csv, table_c_controls.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m analysis.draft_tables results/<run>")
    main(sys.argv[1])
