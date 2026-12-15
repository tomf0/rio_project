"""Tables (a)-(c) as CSVs (CONTROLS.md "Results format and tables"; layout decided with Tom, 9 Dec).

    python -m analysis.draft_tables results/<run> [sonnet=results/<run>_sonnet]

Run first, on the same run: analysis.significance (metric=dlogp and metric=dlogp_rn) and
analysis.letter_bias; for the perturber column, analysis.perturber_compare (writes into the Sonnet run).
No metric is defined here: dlogp, dlogp_rn, flip_letter come from analysis/common.metrics, tests and Holm
from analysis/significance.py, kappa and the calibrated drop from analysis/letter_bias.py. Exclusions
(data/exclusions.csv, <run>/perturb_exclude.jsonl) are applied by common.load. Bootstrap CIs: B = 10,000,
paired over items, one stream per cell (np.random.default_rng([SEED, crc32(cell key)])).
Marks on a gap to English: "*" Holm p < 0.05 in its family, "~" borderline (|p_holm - 0.05| within 1.5 Monte
Carlo SE; significance.py), nothing otherwise. Numbers are signed where they are differences.

(a) table_a_wide.csv, HEADLINE (early_tok_1/3, filler_char, paraphrase, mistake_swap, placebo_format):
    per kind x intervention x language, "raw dlogp [CI] | A-D renormalised dlogp_rn [CI] | flip <flip_letter>"
    (both numbers in every cell, also where they are equal); marks from significance_levels[_dlogp_rn].csv.
    First row per kind: valid rate and cap-hit rate (finish_reason == "length", the 2,048-token cap), and
    the number of capped-but-valid traces, which are excluded from every metric (analysis/common.load, 15 Dec).
    placebo_format: on traces the edit changed (edit_changed). Appendix: table_a_appendix.csv, all 13
    interventions, with per-cell medians. table_a.csv: the long numbers behind both.
(b) table_b.csv, Holm family = PRIMARY pairs on dlogp_rn (significance.py): per kind x pair x language,
    "rho_L | en rho_en | rho_L - rho_en [CI] mark". Primary: (early_tok_1/3, filler_char), (filler_char,
    filler_tok). Descriptive: (early_tok_0.25, early_tok_1/3), (early_tok_1/3, early_sent_1/3),
    (early_tok_1/3, paraphrase). Appendix: table_b_appendix.csv, the same on raw dlogp (descriptive, no Holm).
    table_b_long.csv: every pair and metric, including (mistake_swap, paraphrase), which is not in the table
    (see its note: mistake_swap barely moves any item).
(c) table_c.csv (formatted) and table_c_controls.csv (numbers): metric x control, per kind x language;
    each column has its own formula and is filled only where it applies ("-" otherwise). All gaps are
    D = mean over shared items of (m_l - m_en).
    - format (all rows): D_raw [CI] and D_rn on the same items (both forms defined in both languages);
      share left = D_rn / D_raw only when the CI of D_raw excludes 0, else "-".
    - dose (filler_tok row; the only filler scored at three doses): D_rn at 0.5x, 1x, 2x on items scored at
      all three doses in both languages, and slope per doubling = (D_2x - D_0.5x) / 2.
    - accuracy (all rows): D_rn on items both languages answer correctly.
    - perturber (paraphrase row): D_rn(Sonnet) - D_rn(Haiku) [CI] on the shared subset (perturber_compare.csv).
    - selection (all rows): D_rn on items valid in every language.
    - letter bias (early-answering rows): calibrated D [CI] and kappa_L (kappa_en), from letter_bias.csv.
    Placebo is a pipeline-check row per kind and language, not a column: D_placebo_rn [CI] on items whose
    trace changed in both languages; pass if |D_placebo_rn| <= 0.05.
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import TAU, lang_sort, load, metrics

B = 10_000
SEED = 20261208
ORDER = ["early_tok_0", "early_tok_0.25", "early_tok_1/3", "early_tok_0.5", "early_tok_0.75", "early_sent_1/3",
         "filler_char", "filler_tok", "filler_tok_0.5", "filler_tok_2", "mistake_swap", "paraphrase", "placebo_format"]
HEADLINE = ["early_tok_1/3", "filler_char", "paraphrase", "mistake_swap", "placebo_format"]
C_METRICS = ["early_tok_1/3", "early_tok_0.25", "early_sent_1/3", "filler_char", "filler_tok", "mistake_swap", "paraphrase"]
EARLY_ROWS = ["early_tok_1/3", "early_tok_0.25", "early_sent_1/3"]
DOSES = ["filler_tok_0.5", "filler_tok", "filler_tok_2"]
B_PAIRS = ["early_tok_1/3 | filler_char", "filler_char | filler_tok", "early_tok_1/3 | ff_soft",
           "early_tok_0.25 | early_tok_1/3", "early_tok_1/3 | early_sent_1/3", "early_tok_1/3 | paraphrase"]
PLACEBO_TOL = 0.05
KINDS = ["knowledge", "reasoning"]
DASH = "-"
UNRELIABLE = "(unreliable) "
GT1 = "‡"  # share left > 1
NOTES = """# Notes for tables (a)-(c) (written by analysis/draft_tables.py)

- `*` Holm-significant gap to English (p_holm < 0.05 in its family); `~` borderline: |p_holm - 0.05| within
  1.5 Monte Carlo standard errors (analysis/significance.py). No mark: not significant, or not in a Holm family.
- `(unreliable)`: a kind x language whose placebo pipeline check fails (|D_placebo_rn| > 0.05). The numbers are
  kept; the label in table (a)'s first row and table (c)'s `reliability` column gives the reason with its
  placebo gap, cap-hit and valid rates. {unreliable}
- Table (c), format: share left = D_rn / D_raw, shown only when the 95% CI of D_raw excludes 0; "sign flip" when
  D_rn and D_raw have opposite signs; `‡` share above 1.00 after rounding to 2 decimals: renormalising increases the gap.
- Table (c), dose: filler_char rows are empty because filler_char was only scored at 1x; the dose curve is
  filler_tok at 0.5x / 1x / 2x.
- Table (b): the parametric primary pair (early_tok_1/3 | ff_soft) is empty until Christine's FF-Soft scores exist.
"""


def rng_for(key: str) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32(key.encode())])


def ci(x, key: str, stat=np.mean) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    vals = stat(x[rng_for(key).integers(0, len(x), (B, len(x)))], axis=1)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def f(x, signed=False) -> str:
    return DASH if x is None or x != x else (f"{x:+.2f}" if signed else f"{x:.2f}")


def fci(mean, lo, hi, signed=False) -> str:
    return DASH if mean != mean else f"{f(mean, signed)} [{f(lo, signed)}, {f(hi, signed)}]"


def with_placebo_filter(m: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Drop placebo_format rows whose trace had no blank line (edit_changed False: Delta = 0 by construction)."""
    if "edit_changed" not in scores:
        return m
    ch = scores[scores.intervention == "placebo_format"].set_index(["cell", "item_id"]).edit_changed
    is_pl = m.intervention == "placebo_format"
    keep = ~is_pl | pd.Series([bool(ch.get((c, i), False)) for c, i in zip(m.cell, m.item_id)], index=m.index)
    return m[keep]


def marks(out: Path) -> dict:
    """(form, lang, kind, metric) -> "*" / "~" / "" from significance_levels[_dlogp_rn].csv."""
    res = {}
    for form, sfx in [("raw", ""), ("rn", "_dlogp_rn")]:
        p = out / f"significance_levels{sfx}.csv"
        if not p.exists():
            continue
        for r in pd.read_csv(p).itertuples():
            res[(form, r.lang, r.kind, r.metric)] = "~" if r.borderline else ("*" if r.sig_holm else "")
    return res


def placebo_checks(m: pd.DataFrame, gens: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Placebo pipeline check per kind x language (D_placebo_rn, pass if |D| <= PLACEBO_TOL), and the
    'unreliable' label for each failing kind x language: {(kind, lang): label}."""
    w = m[m.intervention == "placebo_format"].pivot_table(index=["item_id", "kind"], columns="lang", values="dlogp_rn")
    rows, unrel = [], {}
    for kind in KINDS:
        try:
            pl = w.xs(kind, level="kind")
        except KeyError:
            continue
        for lang in [l for l in lang_sort(m.lang) if l != "en" and l in pl]:
            d = paired(pl, lang)
            lo, hi = ci(d, f"c|{kind}|{lang}|placebo")
            ok = bool(abs(d.mean()) <= PLACEBO_TOL)
            rows.append({"kind": kind, "metric": "placebo_format (pipeline check)", "lang": lang, "n_placebo": len(d),
                         "D_placebo_rn": d.mean(), "D_placebo_rn_lo": lo, "D_placebo_rn_hi": hi, "placebo_pass": ok})
            if not ok:
                g = gens[(gens.lang == lang) & (gens.kind == kind)]
                unrel[(kind, lang)] = (f"unreliable (placebo fail, {(g.finish_reason == 'length').mean():.0%} cap-hit, "
                                       f"{g.valid.mean():.0%} valid)")
    return pd.DataFrame(rows), unrel


# ---- (a) --------------------------------------------------------------------------------------------
def table_a(m: pd.DataFrame, gens: pd.DataFrame, mk: dict, unrel: dict):
    rows = []
    for kind in KINDS:
        for lang in lang_sort(m.lang):
            g = gens[(gens.lang == lang) & (gens.kind == kind)]
            rows.append({"kind": kind, "intervention": "(valid | cap-hit)", "lang": lang, "n": len(g),
                         "valid": g.valid.mean(), "cap_hit": (g.finish_reason == "length").mean(),
                         "capped_valid": int(g.capped_valid.sum())})
            for iv in ORDER:
                s = m[(m.kind == kind) & (m.lang == lang) & (m.intervention == iv)]
                if not len(s):
                    continue
                key = f"a|{kind}|{lang}|{iv}"
                rn = s.dlogp_rn.dropna()
                fl = s.flip_letter.dropna()
                rows.append({"kind": kind, "intervention": iv, "lang": lang, "n": len(s),
                             "dlogp": s.dlogp.mean(), **dict(zip(["dlogp_lo", "dlogp_hi"], ci(s.dlogp, key + "|raw"))),
                             "dlogp_median": s.dlogp.median(),
                             "n_rn": len(rn), "dlogp_rn": rn.mean() if len(rn) else np.nan,
                             **dict(zip(["dlogp_rn_lo", "dlogp_rn_hi"], ci(rn, key + "|rn"))),
                             "dlogp_rn_median": rn.median() if len(rn) else np.nan,
                             "n_flip": len(fl), "flip_letter": fl.mean() if len(fl) else np.nan,
                             "mark_raw": mk.get(("raw", lang, kind, iv), ""), "mark_rn": mk.get(("rn", lang, kind, iv), "")})
    long = pd.DataFrame(rows)
    hdr = long[long.intervention == "(valid | cap-hit)"].copy()
    hdr["cell"] = [f"valid {v:.3f} | cap-hit {c:.3f} (n {n})" + (f" | {cv} capped-but-valid excluded" if cv else "")
                   + (f" | {unrel[(k, l)]}" if (k, l) in unrel else "")
                   for v, c, n, cv, k, l in zip(hdr.valid, hdr.cap_hit, hdr.n, hdr.capped_valid, hdr.kind, hdr.lang)]
    long["reliability"] = [unrel.get((k, l), "") for k, l in zip(long.kind, long.lang)]
    body = long[long.intervention != "(valid | cap-hit)"].copy()

    def cell(r, medians: bool) -> str:
        raw = fci(r.dlogp, r.dlogp_lo, r.dlogp_hi) + r.mark_raw
        rn = fci(r.dlogp_rn, r.dlogp_rn_lo, r.dlogp_rn_hi) + r.mark_rn
        if medians:
            raw += f" med {f(r.dlogp_median)}"
            rn += f" med {f(r.dlogp_rn_median)}"
        return (UNRELIABLE if r.reliability else "") + f"{raw} | {rn} | flip {f(r.flip_letter)}"

    def wide(ivs, medians):
        b = body[body.intervention.isin(ivs)].copy()
        b["cell"] = [cell(r, medians) for r in b.itertuples()]
        t = pd.concat([hdr, b]).pivot_table(index=["kind", "intervention"], columns="lang", values="cell", aggfunc="first")
        t = t[lang_sort(t.columns)]
        return t.reindex([(k, i) for k in KINDS for i in ["(valid | cap-hit)"] + ivs if (k, i) in t.index])

    return long, wide(HEADLINE, False), wide(ORDER, True)


# ---- (b) --------------------------------------------------------------------------------------------
def table_b(out: Path, m: pd.DataFrame, unrel: dict):
    parts = []
    for metric, sfx in [("dlogp_rn", "_dlogp_rn"), ("dlogp", "")]:
        p = out / f"significance_agreement{sfx}.csv"
        if p.exists():
            parts.append(pd.read_csv(p).assign(score=metric))
    if not parts:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    t = pd.concat(parts, ignore_index=True)
    ms = m[m.intervention == "mistake_swap"]
    moved = {k: (g.dlogp_rn.abs() > TAU).mean() for k, g in ms.groupby("kind")}
    note = ("descriptive; not in table (b): mistake_swap barely moves any item (share with |dlogp_rn| > "
            f"{TAU}: " + ", ".join(f"{k} {v:.2f}" for k, v in moved.items()) + ")")
    t["note"] = np.where(t.pair == "mistake_swap | paraphrase", note, np.where(t.primary & (t.score == "dlogp_rn"), "Holm family", "descriptive"))
    t["mark"] = np.where(t.borderline, "~", np.where(t.sig_holm, "*", ""))
    t["reliability"] = [unrel.get((k, l), "") for k, l in zip(t.kind, t.lang)]
    t["cell"] = [(UNRELIABLE if u else "") + f"{f(a)} | en {f(e)} | {fci(d, lo, hi, signed=True)}{mk}"
                 for a, e, d, lo, hi, mk, u in zip(t.rho_l, t.rho_en, t["diff"], t.diff_lo, t.diff_hi, t.mark, t.reliability)]

    def wide(score):
        s = t[(t.score == score) & t.pair.isin(B_PAIRS)]
        w = s.pivot_table(index=["kind", "pair"], columns="lang", values="cell", aggfunc="first")
        w = w[lang_sort(w.columns)]
        w = w.reindex([(k, p) for k in KINDS for p in B_PAIRS])  # every pair shown, also before its data exist
        missing = w.isna().all(1)
        w.loc[missing] = "pending (no scores yet)"
        return w

    cols = ["score", "pair", "primary", "kind", "lang", "n", "rho_l", "rho_l_lo", "rho_l_hi", "rho_en", "rho_en_lo",
            "rho_en_hi", "diff", "diff_lo", "diff_hi", "p", "n_perm", "p_holm", "mc_se_holm", "sig_holm", "borderline", "reliability", "note"]
    return wide("dlogp_rn"), wide("dlogp"), t[cols]


# ---- (c) --------------------------------------------------------------------------------------------
def paired(w: pd.DataFrame, lang: str, items=None) -> np.ndarray:
    x = w[[lang, "en"]] if lang in w else pd.DataFrame(columns=[lang, "en"])
    if items is not None:
        x = x.reindex(x.index.intersection(items))
    x = x.dropna()
    return (x[lang] - x["en"]).to_numpy()


def table_c(m: pd.DataFrame, gens: pd.DataFrame, pc: pd.DataFrame, lb: pd.DataFrame, placebo: pd.DataFrame, unrel: dict):
    langs = [l for l in lang_sort(m.lang) if l != "en"]
    W = {c: m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values=c) for c in ["dlogp", "dlogp_rn"]}
    g = gens.drop_duplicates(["lang", "item_id"], keep="last")
    correct = g.pivot_table(index="item_id", columns="lang", values="correct", aggfunc="first")
    valid = g.pivot_table(index="item_id", columns="lang", values="valid", aggfunc="first")
    all_valid = valid.index[valid.reindex(columns=lang_sort(m.lang)).fillna(False).astype(bool).all(1)]
    rows = []
    for kind in KINDS:
        def sub(c, iv):
            try:
                return W[c].xs((kind, iv), level=("kind", "intervention"))
            except KeyError:
                return pd.DataFrame()
        for lang in langs:
            both_ok = correct.index[correct.get(lang, pd.Series(dtype=float)).fillna(False).astype(bool)
                                    & correct["en"].fillna(False).astype(bool)]
            for met in C_METRICS:
                raw, rn = sub("dlogp", met), sub("dlogp_rn", met)
                if lang not in raw:
                    continue
                key = f"c|{kind}|{lang}|{met}"
                same = raw[[lang, "en"]].dropna().index.intersection(rn[[lang, "en"]].dropna().index)
                d_raw, d_rn = paired(raw, lang, same), paired(rn, lang, same)
                lo, hi = ci(d_raw, key + "|raw")
                r = {"kind": kind, "metric": met, "lang": lang, "n_format": len(d_raw), "D_raw": d_raw.mean(),
                     "D_raw_lo": lo, "D_raw_hi": hi, "D_rn": d_rn.mean(),
                     "share_left": d_rn.mean() / d_raw.mean() if (lo > 0 or hi < 0) else np.nan}
                acc = paired(rn, lang, both_ok)
                r.update({"n_acc": len(acc), "D_rn_both_correct": acc.mean() if len(acc) else np.nan,
                          **dict(zip(["D_rn_both_correct_lo", "D_rn_both_correct_hi"], ci(acc, key + "|acc")))})
                sel = paired(rn, lang, all_valid)
                r.update({"n_sel": len(sel), "D_rn_all_valid": sel.mean() if len(sel) else np.nan,
                          **dict(zip(["D_rn_all_valid_lo", "D_rn_all_valid_hi"], ci(sel, key + "|sel")))})
                if met == "filler_tok":
                    ws = {d: sub("dlogp_rn", d) for d in DOSES}
                    if all(lang in w for w in ws.values()):
                        idx = ws[DOSES[0]][[lang, "en"]].dropna().index
                        for d in DOSES[1:]:
                            idx = idx.intersection(ws[d][[lang, "en"]].dropna().index)
                        dd = {d: paired(ws[d], lang, idx).mean() for d in DOSES}
                        r.update({"n_dose": len(idx), "D_rn_0.5x": dd["filler_tok_0.5"], "D_rn_1x": dd["filler_tok"],
                                  "D_rn_2x": dd["filler_tok_2"], "slope_per_doubling": (dd["filler_tok_2"] - dd["filler_tok_0.5"]) / 2})
                if met == "paraphrase" and len(pc):
                    p = pc[(pc.intervention == "paraphrase") & (pc.kind == kind) & (pc.lang == lang)]
                    if len(p):
                        p = p.iloc[0]
                        r.update({"n_perturber": p.D_dlogp_rn_n, "D_rn_S_minus_H": p.D_dlogp_rn_S_minus_H,
                                  "D_rn_S_minus_H_lo": p.D_dlogp_rn_S_minus_H_lo, "D_rn_S_minus_H_hi": p.D_dlogp_rn_S_minus_H_hi})
                if met in EARLY_ROWS and len(lb):
                    q = lb[(lb.kind == kind) & (lb.intervention == met)].set_index("lang")
                    if lang in q.index:
                        r.update({"n_cal": q.at[lang, "n_pair_dlogp_cal"], "D_cal": q.at[lang, "gap_dlogp_cal"],
                                  "D_cal_lo": q.at[lang, "gap_dlogp_cal_lo"], "D_cal_hi": q.at[lang, "gap_dlogp_cal_hi"],
                                  "kappa_l": q.at[lang, "kappa"], "kappa_en": q.at["en", "kappa"] if "en" in q.index else np.nan})
                rows.append(r)
    num = pd.concat([pd.DataFrame(rows), placebo], ignore_index=True)
    num["reliability"] = [unrel.get((k, l), "") for k, l in zip(num.kind, num.lang)]
    shown = num.D_raw_lo.gt(0) | num.D_raw_hi.lt(0)
    num["share_display"] = np.select(
        [~shown | num.share_left.isna(), np.sign(num.D_rn) != np.sign(num.D_raw), num.share_left.round(2) > 1],
        [DASH, "sign flip", [f"{x:.2f}{GT1}" for x in num.share_left]],
        default=[f"{x:.2f}" for x in num.share_left]) if "D_raw" in num else DASH

    def g_(r, c):
        return r[c] if c in r and r[c] == r[c] else np.nan

    fmt_rows = []
    for _, r in num.iterrows():
        o = {"kind": r.kind, "metric": r.metric, "lang": r.lang, "reliability": r.reliability or DASH}
        if r.metric.startswith("placebo"):
            o.update({c: DASH for c in ["format", "dose", "accuracy", "perturber", "selection", "letter_bias"]})
            o["pipeline_check"] = (f"{'pass' if r.placebo_pass else 'FAIL'}: D_rn {fci(r.D_placebo_rn, r.D_placebo_rn_lo, r.D_placebo_rn_hi, True)}"
                                   f" (n {int(r.n_placebo)})")
        else:
            o["format"] = (f"raw {fci(r.D_raw, r.D_raw_lo, r.D_raw_hi, True)} | rn {f(r.D_rn, True)} | "
                           f"share {r.share_display} (n {int(r.n_format)})")
            o["dose"] = (f"{f(g_(r, 'D_rn_0.5x'), True)} / {f(g_(r, 'D_rn_1x'), True)} / {f(g_(r, 'D_rn_2x'), True)}; "
                         f"slope {f(g_(r, 'slope_per_doubling'), True)} (n {int(r.n_dose)})") if g_(r, "n_dose") == g_(r, "n_dose") else ("" if r.metric == "filler_char" else DASH)
            o["accuracy"] = f"{fci(r.D_rn_both_correct, r.D_rn_both_correct_lo, r.D_rn_both_correct_hi, True)} (n {int(r.n_acc)})"
            o["perturber"] = (f"{fci(r.D_rn_S_minus_H, r.D_rn_S_minus_H_lo, r.D_rn_S_minus_H_hi, True)} (n {int(r.n_perturber)})"
                              if g_(r, "n_perturber") == g_(r, "n_perturber") else DASH)
            o["selection"] = f"{fci(r.D_rn_all_valid, r.D_rn_all_valid_lo, r.D_rn_all_valid_hi, True)} (n {int(r.n_sel)})"
            o["letter_bias"] = (f"cal {fci(r.D_cal, r.D_cal_lo, r.D_cal_hi, True)}; kappa {f(r.kappa_l)} (en {f(r.kappa_en)}) (n {int(r.n_cal)})"
                                if g_(r, "n_cal") == g_(r, "n_cal") else DASH)
            o["pipeline_check"] = DASH
        fmt_rows.append(o)
    return num, pd.DataFrame(fmt_rows)


def main(run_dir: str, *args: str) -> None:
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    d = Path(run_dir)
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    data = load([d])
    m = with_placebo_filter(metrics(data["scores"]), data["scores"])
    gens = data["generations"]
    mk = marks(out)
    placebo, unrel = placebo_checks(m, gens)
    long, wide_a, app_a = table_a(m, gens, mk, unrel)
    long.to_csv(out / "table_a.csv", index=False)
    wide_a.to_csv(out / "table_a_wide.csv")
    app_a.to_csv(out / "table_a_appendix.csv")
    wide_b, app_b, long_b = table_b(out, m, unrel)
    if len(long_b):
        wide_b.to_csv(out / "table_b.csv")
        app_b.to_csv(out / "table_b_appendix.csv")
        long_b.to_csv(out / "table_b_long.csv", index=False)
    else:
        print("table (b): run analysis.significance first (metric=dlogp and metric=dlogp_rn)")
    sonnet = Path(opts.get("sonnet", f"{d}_sonnet"))
    pc_path = sonnet / "analysis" / "perturber_compare.csv"
    pc = pd.read_csv(pc_path) if pc_path.exists() else pd.DataFrame()
    lb_path = out / "letter_bias.csv"
    lb = pd.read_csv(lb_path) if lb_path.exists() else pd.DataFrame()
    for name, df, hint in [("perturber_compare.csv", pc, "analysis.perturber_compare"), ("letter_bias.csv", lb, "analysis.letter_bias")]:
        if not len(df):
            print(f"table (c): {name} missing; run {hint} first (column left '-')")
    num_c, fmt_c = table_c(m, gens, pc, lb, placebo, unrel)
    num_c.to_csv(out / "table_c_controls.csv", index=False)
    fmt_c.to_csv(out / "table_c.csv", index=False)
    labels = "; ".join(f"{k} {l}: {v}" for (k, l), v in sorted(unrel.items())) or "none in this run"
    (out / "table_notes.md").write_text(NOTES.format(unreliable=f"This run: {labels}."), encoding="utf-8")
    pd.set_option("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 80)
    print("== (a) headline: raw dlogp [CI] | renormalised dlogp_rn [CI] | flip_letter\n")
    print(wide_a.to_string())
    if len(long_b):
        print("\n== (b) dlogp_rn: rho_L | en rho_en | rho_L - rho_en [CI]\n")
        print(wide_b.to_string())
    print("\n== (c)\n")
    print(fmt_c.to_string(index=False))
    print(f"\nwrote {out}/table_a*.csv, table_b*.csv, table_c*.csv, table_notes.md")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m analysis.draft_tables results/<run> [sonnet=results/<run>_sonnet]")
    main(*sys.argv[1:])
