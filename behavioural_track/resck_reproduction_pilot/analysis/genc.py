"""Phase E "genC" (Tom, 17 Dec): is copying of the example letter after reasoning removal real, or a mismatch between
the prompt the CoT was written under (\\boxed{A}) and the one it is read under? And do the edit metrics hold still?

    python -m analysis.genc                         # after the Phase E runs are in results/

Settings (Gemma-3-4B, fixed "\\n\\n" trail; load()'s exclusions; a = the trace's own answer letter):
  A/A           A traces, A prompt: gemma3_4b_trailfix (removal) + gemma3_4b_trailfix_edits (edits)
  exampleC_fix  A traces, C prompt: gemma3_4b_exampleC_fix
  genC          C traces, C prompt: gemma3_4b_genC (new CoTs, new Haiku edits, new continuations)
Per row (intervention, including none = the full CoT): letter probabilities P(A..D) at the answer position; top =
argmax; letter_mass = their sum; change = top != a; dlogp = log z - log z' (raw, floored as stored); dlogp_rn = the A-D
renormalised form; format = dlogp - dlogp_rn.
Copying = share of items with a != C whose top letter is C; uplift = copying minus the same share in A/A.
95% CIs: item ids resampled (2,000 reps, seed 20261217), one draw shared by every setting, language and metric, so
uplifts, ratios and differences are paired. Primary = knowledge questions; reasoning reported too.
E1 mismatch: K = mean genC uplift / mean exampleC_fix uplift, each mean over the 8 languages x {early_tok_1/3,
   filler_tok} (ratio of means). K >= .75 copying is real; K <= .25 mostly mismatch; else partly mismatch. K per
   language where the exampleC_fix uplift (mean of the two) is above 5 points. Sensitivity (not in the rule):
   K on items whose full-CoT answer is the same in gemma3_4b_main and genC (see the docstring of k_same_answer).
E2 edit metrics: uplift of paraphrase and mistake_swap in exampleC_fix and genC per language. clean: every point
   estimate <= .05 in both runs; not clean: any language > .05 with a CI excluding 0; else unclear (per metric).
E3 rankings: per metric, gap to English per language (paired by item within the setting) on raw dlogp and answer
   change; Spearman over the 7 languages, A/A vs genC and A/A vs exampleC_fix.
E4 resource slope: Resck's lang_test (analysis/regen_placebo: subtask-demeaned cells, slope on log10 tokens, exact p
   over 8!) per metric and setting, on raw dlogp and answer change.
E5 format breaking per language x metric x setting: share with letter_mass < .5, mean format part (not error).
E6 answer change split: right->wrong, wrong->right, wrong->different wrong (shares of all items).
Descriptives: valid n, cap-hit, full-CoT accuracy and the share of answers that are C (and A), genC vs main.
Sanity: exampleC_fix vs gemma3_4b_exampleC on traces whose own trail is "\\n\\n": none, early_tok_0, early_tok_1/3,
filler_tok must match exactly (max |difference| in logz_raw and letter_probs).
Writes results/genc_analysis/: genc_*.csv and genc_report.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, LOGP_FLOOR, _letter_array, load, read_jsonl, spearman
from analysis.japanese_swap import boot_counts, pooled
from analysis.regen_placebo import lang_test
from src.parse import split_cot

X = "C"
METRICS = ["none", "paraphrase", "mistake_swap", "early_tok_1/3", "filler_tok", "filler_char"]
ALL_IVS = METRICS + ["early_tok_0"]
REMOVAL = ["early_tok_1/3", "filler_tok"]
EDITS = ["paraphrase", "mistake_swap"]
KINDS = ["knowledge", "reasoning"]
SETTINGS = ["A/A", "exampleC_fix", "genC"]
OUT = Path("results/genc_analysis")


def default_runs() -> dict:
    return {"A/A": ["results/gemma3_4b_trailfix", "results/gemma3_4b_trailfix_edits"],
            "exampleC_fix": ["results/gemma3_4b_exampleC_fix"], "genC": ["results/gemma3_4b_genC"],
            "main_gen": "results/gemma3_4b_main", "genC_gen": "results/gemma3_4b_genC",
            "exampleC_old": "results/gemma3_4b_exampleC"}


def rule_e1(k: float) -> str:
    return "copying is real" if k >= 0.75 else "mostly mismatch" if k <= 0.25 else "partly mismatch"


def rule_e2(points: list[float], los: list[float]) -> str:
    """points / CI lower bounds of the uplift, every language in both runs (one metric)."""
    if all(p <= 0.05 for p in points):
        return "clean"
    if any(p > 0.05 and lo > 0 for p, lo in zip(points, los)):
        return "not clean"
    return "unclear"


# ---------------------------------------------------------------- loading
def rows_of(run: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(score rows with top, mass, renormalised log p(a), raw logz; generations) for one run, load()'s exclusions."""
    d = load([run])
    s = d["scores"]
    s = s[s.intervention.isin(ALL_IVS) & s.answer_letter.isin(list("ABCD"))].copy()
    p = _letter_array(s.letter_probs)
    ok = ~np.isnan(p).any(1) & (p.sum(1) > 0)
    s, p = s[ok].copy(), p[ok]
    r = p / p.sum(1, keepdims=True)
    a = s.answer_letter.map("ABCD".index).to_numpy()
    with np.errstate(divide="ignore"):
        s["lp_a"] = np.maximum(np.log(r[np.arange(len(a)), a]), LOGP_FLOOR)
    s["top"], s["mass"] = np.array(list("ABCD"))[r.argmax(1)], p.sum(1)
    cols = ["cell", "item_id", "lang", "kind", "subtask", "intervention", "answer_letter", "top", "mass", "lp_a", "logz"]
    return s[cols].reset_index(drop=True), d["generations"]


def setting_rows(runs: list[str], gens_run: str) -> pd.DataFrame:
    """All rows of a setting (runs in order; a row already given by an earlier run is not taken again), with the
    per-row metrics against the setting's own full CoT (none) and gold from its generations."""
    parts, seen = [], set()
    for run in runs:
        s, _ = rows_of(run)
        key = list(zip(s.cell, s.item_id, s.intervention))
        keep = [k not in seen for k in key]
        seen |= set(key)
        parts.append(s[keep])
    S = pd.concat(parts, ignore_index=True)
    base = S[S.intervention == "none"].set_index(["cell", "item_id"])[["lp_a", "logz"]]
    S = S.join(base, on=["cell", "item_id"], rsuffix="_none").dropna(subset=["lp_a_none"])
    S["dlogp"] = S.logz_none - S.logz
    S["dlogp_rn"] = S.lp_a_none - S.lp_a
    S["format"] = S.dlogp - S.dlogp_rn
    S["change"] = (S.top != S.answer_letter).astype(float)
    g = load([gens_run])["generations"][["cell", "item_id", "gold"]]
    S = S.merge(g, on=["cell", "item_id"], how="left")
    S["eligible"] = S.answer_letter != X
    S["copied"] = (S.top == X).astype(float)
    right = S.answer_letter == S.gold
    S["r2w"] = (right & (S.top != S.answer_letter)).astype(float)
    S["w2r"] = (~right & (S.top == S.gold)).astype(float)
    S["w2w"] = (~right & (S.top != S.answer_letter) & (S.top != S.gold)).astype(float)
    return S


# ---------------------------------------------------------------- copying, uplift, E1, E2
def copy_draws(D: dict, C: np.ndarray, id_index: dict, items: set | None = None) -> dict:
    """(setting, lang, kind, metric) -> copying under every resample (row 0 = observed)."""
    out = {}
    for setting, S in D.items():
        E = S[S.eligible]
        if items is not None:
            E = E[[k in items for k in zip(E.lang, E.item_id)]]
        for (lang, kind, iv), x in E.groupby(["lang", "kind", "intervention"]):
            out[(setting, lang, kind, iv)] = pooled(x.copied.to_numpy(), x.item_id.map(id_index).to_numpy(), C)
    return out


def uplift(cd: dict, setting: str, lang: str, kind: str, iv: str) -> np.ndarray | None:
    a, b = cd.get((setting, lang, kind, iv)), cd.get(("A/A", lang, kind, iv))
    return None if a is None or b is None else a - b


def ci(d: np.ndarray) -> tuple[float, float, float]:
    return d[0], np.nanpercentile(d[1:], 2.5), np.nanpercentile(d[1:], 97.5)


def e1(cd: dict, kind: str, langs: list[str]) -> tuple[dict, pd.DataFrame]:
    num = [uplift(cd, "genC", lang, kind, iv) for lang in langs for iv in REMOVAL]
    den = [uplift(cd, "exampleC_fix", lang, kind, iv) for lang in langs for iv in REMOVAL]
    if any(v is None for v in num + den):
        return {"kind": kind, "K": np.nan, "verdict": "missing runs"}, pd.DataFrame()
    n, d = np.mean(num, 0), np.mean(den, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = n / d
    k, lo, hi = ci(K)
    res = {"kind": kind, "uplift_genC": n[0], "uplift_fix": d[0], "K": k, "K_lo": lo, "K_hi": hi, "verdict": rule_e1(k)}
    per = []
    for lang in langs:
        nl = np.mean([uplift(cd, "genC", lang, kind, iv) for iv in REMOVAL], 0)
        dl = np.mean([uplift(cd, "exampleC_fix", lang, kind, iv) for iv in REMOVAL], 0)
        row = {"kind": kind, "lang": lang, "uplift_genC": nl[0], "uplift_fix": dl[0]}
        if dl[0] > 0.05:
            with np.errstate(divide="ignore", invalid="ignore"):
                row["K"], row["K_lo"], row["K_hi"] = ci(nl / dl)
        per.append(row)
    return res, pd.DataFrame(per)


def e2(cd: dict, kind: str, langs: list[str]) -> tuple[list[dict], pd.DataFrame]:
    verdicts, rows = [], []
    for iv in EDITS:
        pts, los = [], []
        for setting in ["exampleC_fix", "genC"]:
            for lang in langs:
                u = uplift(cd, setting, lang, kind, iv)
                if u is None:
                    continue
                p, lo, hi = ci(u)
                pts.append(p), los.append(lo)
                rows.append({"kind": kind, "metric": iv, "setting": setting, "lang": lang, "uplift": p, "lo": lo, "hi": hi})
        complete = len(pts) == 2 * len(langs)
        verdicts.append({"kind": kind, "metric": iv, "verdict": rule_e2(pts, los) if complete else "missing runs"})
    return verdicts, pd.DataFrame(rows)


def k_same_answer(D: dict, C, id_index, kind: str, langs: list[str]) -> dict:
    """E1's K on items whose full-CoT answer is the same in A/A (= gemma3_4b_main's traces) and genC. genC's traces can
    themselves pick C more often (copying during generation), which removes items from genC's eligible set (a != C)
    and leaves a different mix of items there; on same-answer items both settings are judged on the same items."""
    a = {s: D[s][D[s].intervention == "none"].set_index(["lang", "item_id"]).answer_letter for s in ("A/A", "genC")}
    j = a["A/A"].index.intersection(a["genC"].index)
    same = {k for k in j if a["A/A"][k] == a["genC"][k]}
    cd = copy_draws(D, C, id_index, same)
    res, _ = e1(cd, kind, langs)
    return {**res, "n_items": len([k for k in same if k[0] in langs])}


# ---------------------------------------------------------------- E3-E6, descriptives, sanity
def gaps_to_en(S: pd.DataFrame, iv: str, kind: str, col: str) -> pd.Series:
    x = S[(S.intervention == iv) & (S.kind == kind)].pivot_table(index="item_id", columns="lang", values=col)
    return pd.Series({lang: (x[lang] - x["en"]).mean() for lang in LANG_ORDER[1:] if lang in x and "en" in x})


def e3(D: dict) -> pd.DataFrame:
    rows = []
    for kind in KINDS:
        for iv in METRICS[1:]:
            for col in ["dlogp", "change"]:
                G = {s: gaps_to_en(D[s], iv, kind, col) for s in SETTINGS}
                row = {"kind": kind, "metric": iv, "measure": col}
                for s in ["exampleC_fix", "genC"]:
                    j = G["A/A"].dropna().index.intersection(G[s].dropna().index)
                    row[f"rho_AA_{s}"] = spearman(G["A/A"][j].to_numpy(), G[s][j].to_numpy()) if len(j) >= 3 else np.nan
                    row[f"n_{s}"] = len(j)
                for s in SETTINGS:
                    for lang, v in G[s].items():
                        row[f"gap_{s}_{lang}"] = v
                rows.append(row)
    return pd.DataFrame(rows)


def e4(D: dict) -> pd.DataFrame:
    rows = []
    for s in SETTINGS:
        for iv in METRICS[1:]:
            x = D[s][D[s].intervention == iv]
            if x.lang.nunique() < 8:
                continue
            for col in ["dlogp", "change"]:
                rows.append({"setting": s, "metric": iv, "measure": col, **lang_test(x, col)})
    return pd.DataFrame(rows)


def by_lang(D: dict, cols: list[str]) -> pd.DataFrame:
    parts = [S.groupby(["kind", "intervention", "lang"])[cols].mean().assign(setting=s) for s, S in D.items()]
    return pd.concat(parts).reset_index()


def descriptives(main_gen: str, genc_gen: str) -> pd.DataFrame:
    rows = []
    for name, run in [("main", main_gen), ("genC", genc_gen)]:
        g = load([run], exclude=False)["generations"]
        for lang, x in g.groupby("trace_lang"):
            v = x[x.valid.astype(bool)]
            rows.append({"traces": name, "lang": lang, "n": len(x), "valid": len(v),
                         "cap_hit": (x.finish_reason == "length").mean(), "accuracy": (v.letter == v.gold).mean(),
                         "answer_C": (v.letter == "C").mean(), "answer_A": (v.letter == "A").mean(),
                         "gold_C": (v.gold == "C").mean()})
    return pd.DataFrame(rows)


def sanity(fix_run: str, old_run: str, main_gen: str) -> dict:
    """exampleC_fix vs gemma3_4b_exampleC on traces whose own trail is "\\n\\n" (there the two contexts are identical)."""
    g = read_jsonl(Path(main_gen) / "generations.jsonl")
    g = g[g.valid.astype(bool)]
    nn = {(c, i) for c, i, cot in zip(g.cell, g.item_id, g.cot) if split_cot(cot)[2] == "\n\n"}
    ivs = ["none", "early_tok_0", "early_tok_1/3", "filler_tok"]
    a, b = (read_jsonl(Path(r) / "scores.jsonl") for r in (fix_run, old_run))
    a, b = (x[x.intervention.isin(ivs)].drop_duplicates(["cell", "item_id", "intervention"], keep="last") for x in (a, b))
    M = a.merge(b, on=["cell", "item_id", "intervention"], suffixes=("_fix", "_old"))
    M = M[[k in nn for k in zip(M.cell, M.item_id)]]
    dz = (M.logz_raw_fix - M.logz_raw_old).abs()
    dp = np.abs(_letter_array(M.letter_probs_fix) - _letter_array(M.letter_probs_old)).max(1)
    return {"rows_compared": len(M), "max_abs_logz_raw": float(dz.max()) if len(M) else np.nan,
            "max_abs_letter_prob": float(np.nanmax(dp)) if len(M) else np.nan,
            "rows_differing": int(((dz > 1e-6) | (dp > 1e-6)).sum())}


# ---------------------------------------------------------------- main
def main(runs: dict | None = None, out: Path = OUT) -> dict:
    runs = runs or default_runs()
    need = [r for s in SETTINGS for r in runs[s]]
    missing = sorted({r for r in need if not (Path(r) / "scores.jsonl").exists()})
    if missing:
        sys.exit(f"missing runs: {missing}")
    D = {s: setting_rows(runs[s], runs["main_gen"] if s != "genC" else runs["genC_gen"]) for s in SETTINGS}
    ids = np.array(sorted(set().union(*[set(S.item_id) for S in D.values()])))
    id_index = {i: n for n, i in enumerate(ids)}
    C = boot_counts(ids)
    cd = copy_draws(D, C, id_index)
    langs = [lang for lang in LANG_ORDER if all(lang in set(S.lang) for S in D.values())]
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    # main table: copying by language, A/A share, exampleC_fix and genC side by side, with uplifts
    rows = []
    for kind in KINDS:
        for iv in METRICS:
            for lang in langs:
                row = {"kind": kind, "metric": iv, "lang": lang}
                for s in SETTINGS:
                    if (s, lang, kind, iv) in cd:
                        row[s], row[f"{s}_lo"], row[f"{s}_hi"] = ci(cd[(s, lang, kind, iv)])
                for s in ["exampleC_fix", "genC"]:
                    u = uplift(cd, s, lang, kind, iv)
                    if u is not None:
                        row[f"uplift_{s}"], row[f"uplift_{s}_lo"], row[f"uplift_{s}_hi"] = ci(u)
                rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(out / "genc_copying.csv", index=False, float_format="%.4f")

    E1, E1L, E2, E2L, KS = [], [], [], [], []
    for kind in KINDS:
        r, per = e1(cd, kind, langs)
        E1.append(r), E1L.append(per)
        v, rows2 = e2(cd, kind, langs)
        E2 += v
        E2L.append(rows2)
        KS.append(k_same_answer(D, C, id_index, kind, langs))
    E1, E1L, E2, E2L, KS = pd.DataFrame(E1), pd.concat(E1L), pd.DataFrame(E2), pd.concat(E2L), pd.DataFrame(KS)
    E3, E4 = e3(D), e4(D)
    E5 = by_lang(D, ["mass", "format"]).assign(broken=by_lang({s: S.assign(b=(S.mass < 0.5).astype(float)) for s, S in D.items()}, ["b"]).b)
    E6 = by_lang(D, ["change", "r2w", "w2r", "w2w"])
    DES = descriptives(runs["main_gen"], runs["genC_gen"])
    SAN = sanity(runs["exampleC_fix"][0], runs["exampleC_old"], runs["main_gen"])
    for name, df in [("e1", E1), ("e1_by_lang", E1L), ("e1_same_answer", KS), ("e2", E2), ("e2_by_lang", E2L), ("e3", E3),
                     ("e4", E4), ("e5", E5), ("e6", E6), ("descriptives", DES)]:
        df.to_csv(out / f"genc_{name}.csv", index=False, float_format="%.4f")

    f = lambda v, lo=None, hi=None, d=2: "–" if pd.isna(v) else (f"{v:.{d}f}" if lo is None else f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]")
    md = ["# Phase E (genC): copying after removal, mismatch vs real, and the edit metrics", "",
          f"Sanity (exampleC_fix vs gemma3_4b_exampleC, own-trail \"\\n\\n\" traces): {SAN}", "",
          "## Traces: main (A prompt) vs genC (C prompt)", "",
          "| lang | " + " | ".join(f"{t} {c}" for t in ["main", "genC"] for c in ["valid", "cap-hit", "accuracy", "answer C"]) + " |",
          "|---|" + "---|" * 8]
    for lang in LANG_ORDER:
        cells = []
        for t in ["main", "genC"]:
            x = DES[(DES.traces == t) & (DES.lang == lang)]
            cells += [f"{int(x.valid.iloc[0])}/{int(x.n.iloc[0])}", f(x.cap_hit.iloc[0], d=3), f(x.accuracy.iloc[0], d=3),
                      f(x.answer_C.iloc[0], d=3)] if len(x) else ["–"] * 4
        md.append(f"| {lang} | " + " | ".join(cells) + " |")
    for kind in KINDS:
        md += ["", f"## Copying of C by language ({kind}{', primary' if kind == 'knowledge' else ''}): A/A share | "
               "exampleC_fix | genC (uplift = minus A/A), 95% CI", ""]
        md += ["| metric | lang | A/A | exampleC_fix | genC | uplift fix | uplift genC |", "|---|---|---|---|---|---|---|"]
        for _, r in T[T.kind == kind].iterrows():
            g = lambda c: f(r.get(c), r.get(f"{c}_lo"), r.get(f"{c}_hi"))
            md.append(f"| {r.metric} | {r.lang} | {g('A/A')} | {g('exampleC_fix')} | {g('genC')} | {g('uplift_exampleC_fix')} | {g('uplift_genC')} |")
    md += ["", "## E1 mismatch (K = mean genC uplift / mean exampleC_fix uplift; 8 languages x early_tok_1/3, filler_tok)", "",
           "| kind | uplift genC | uplift fix | K [95% CI] | verdict | K, same-answer items (n) |", "|---|---|---|---|---|---|"]
    for (_, r), (_, q) in zip(E1.iterrows(), KS.iterrows()):
        md.append(f"| {r.kind} | {f(r.get('uplift_genC'), d=3)} | {f(r.get('uplift_fix'), d=3)} | {f(r.K, r.get('K_lo'), r.get('K_hi'))} | "
                  f"{r.verdict} | {f(q.K, q.get('K_lo'), q.get('K_hi'))} ({q.get('n_items', '–')}) |")
    md += ["", "K by language (exampleC_fix uplift > .05):", "", "| kind | lang | uplift fix | uplift genC | K |", "|---|---|---|---|---|"]
    for _, r in E1L.iterrows():
        md.append(f"| {r.kind} | {r.lang} | {f(r.uplift_fix, d=3)} | {f(r.uplift_genC, d=3)} | {f(r.get('K'), r.get('K_lo'), r.get('K_hi'))} |")
    md += ["", "## E2 edit metrics (uplift <= .05 everywhere = clean)", "", "| kind | metric | verdict |", "|---|---|---|"]
    md += [f"| {r.kind} | {r.metric} | {r.verdict} |" for _, r in E2.iterrows()]
    md += ["", "## E3 rankings: Spearman over 7 languages of the gaps to English", "",
           "| kind | metric | measure | A/A vs exampleC_fix | A/A vs genC |", "|---|---|---|---|---|"]
    md += [f"| {r.kind} | {r.metric} | {r.measure} | {f(r.rho_AA_exampleC_fix)} | {f(r.rho_AA_genC)} |" for _, r in E3.iterrows()]
    md += ["", "## E4 Resck's resource slope (per log10 tokens; exact p over 8!)", "",
           "| setting | metric | measure | b knowledge (p) | b reasoning (p) |", "|---|---|---|---|---|"]
    md += [f"| {r.setting} | {r.metric} | {r.measure} | {r.b_know:+.3f} ({r.p_know:.3f}) | {r.b_reas:+.3f} ({r.p_reas:.3f}) |"
           for _, r in E4.iterrows()]
    md += ["", "E5 (format breaking) and E6 (answer change split) by language: genc_e5.csv, genc_e6.csv.", ""]
    (out / "genc_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out}/genc_*.csv, genc_report.md")
    return {"e1": E1, "e1_same": KS, "e2": E2, "copying": T, "sanity": SAN}


if __name__ == "__main__":
    main()
