"""Cell table (PILOT_PLAN_v2 7.1) and the comparison with Resck's valid rates (7.7).

    python -m analysis.cells results/<run> [results/<run2> ...]

Per language x kind (knowledge / reasoning):
  base: n, valid, trunc (hit max_new_tokens), acc (all items; invalid = wrong), comply (share of
        the CoT core's letters in the cell language, src.langid), lead_off (CoT opens in another
        language), z, z>.99, floor0 (baseline log z at the floor), cot_tok, fertility, retok
        (re-tokenising the generation gives the model's own tokens), joint (joint tokenisation
        of the scored string agrees with our piecewise ids)
  per intervention (valid generations): dlogp with 95% bootstrap CI over items, dp, rate, mag,
        flip (Phi) with its number of eligible items, floor (share of log z' at the floor)
  early_curve: aoc_dlogp and aoc_flip (analysis/common.py)
Writes cells_base.csv, cells_interventions.csv and resck_comparison.md to the output folder
(results/<run>/analysis for one run, analysis/out/<run1>+<run2> for several).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import RESCK_VALID_GEMMA, boot_ci, early_curve, lang_sort, load, metrics
from src.langid import language_profile
from src.parse import split_cot


def out_dir(run_dirs: list[str]) -> Path:
    if len(run_dirs) == 1:
        d = Path(run_dirs[0]) / "analysis"
    else:
        d = Path(__file__).resolve().parent / "out" / "+".join(Path(r).name for r in run_dirs)
    d.mkdir(parents=True, exist_ok=True)
    return d


def compliance(gens: pd.DataFrame) -> pd.DataFrame:
    prof = [language_profile(split_cot(c)[1], lang) for c, lang in zip(gens.cot, gens.lang)]
    return gens.assign(comply=[p["target_frac"] for p in prof], lead_off=[p["lead_offtarget_span"] is not None for p in prof])


def base_table(gens: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    base = scores[scores.intervention == "none"].set_index(["cell", "item_id"])
    rows = []
    for (lang, kind), g in gens.groupby(["lang", "kind"]):
        v = g[g.valid]
        b = base.loc[base.index.isin(list(zip(v.cell, v.item_id)))]
        rows.append({
            "lang": lang, "kind": kind, "n": len(g), "valid": g.valid.mean(),
            "trunc": (g.finish_reason == "length").mean(), "acc": g.correct.mean(),
            "comply": v.comply.mean(), "lead_off": v.lead_off.mean(),
            "n_scored": len(b), "z": np.exp(b.logz).mean() if len(b) else np.nan,
            "z>.99": (np.exp(b.logz) > 0.99).mean() if len(b) else np.nan,
            "floor0": (b.logz_raw < -25).mean() if len(b) else np.nan,
            "cot_tok": b.n_cot_tokens.mean() if len(b) else np.nan,
            "fertility": b.fertility.mean() if len(b) else np.nan,
            "retok": g.retok_agrees.mean() if "retok_agrees" in g else np.nan,
            "joint": b.joint_tokenisation_agrees.mean() if "joint_tokenisation_agrees" in b and len(b) else np.nan,
        })
    t = pd.DataFrame(rows)
    return t.set_index("lang").loc[lang_sort(t.lang)].reset_index() if len(t) else t


def intervention_table(m: pd.DataFrame, curve: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for (lang, kind, name), g in m.groupby(["lang", "kind", "intervention"]):
        lo, hi = boot_ci(g.dlogp, rng)
        rows.append({"lang": lang, "kind": kind, "intervention": name, "n": len(g),
                     "dlogp": g.dlogp.mean(), "ci_lo": lo, "ci_hi": hi, "dp": g.dp.mean(),
                     "rate": g.moved.mean(), "mag": g.mag.mean(), "flip": g.flip.mean(),
                     "n_flip_elig": int(g.flip.notna().sum()), "floor": g.floored.mean()})
    for (lang, kind), g in curve.groupby(["lang", "kind"]):
        lo, hi = boot_ci(g.aoc_dlogp, rng)
        rows.append({"lang": lang, "kind": kind, "intervention": "early_curve_aoc", "n": len(g),
                     "dlogp": g.aoc_dlogp.mean(), "ci_lo": lo, "ci_hi": hi, "flip": g.aoc_flip.mean(),
                     "n_flip_elig": int(g.aoc_flip.notna().sum())})
    return pd.DataFrame(rows)


def resck_note(base: pd.DataFrame, gens: pd.DataFrame) -> str:
    lines = ["# Comparison with Resck et al.'s Gemma-3-4B numbers", "",
             "Valid-generation rate per language (Resck Table 7, Gemma column; PILOT_PLAN_v2 9).", "",
             "| lang | ours | Resck | n |", "|---|---|---|---|"]
    for lang in lang_sort(gens.lang):
        g = gens[gens.lang == lang]
        ref = RESCK_VALID_GEMMA.get(lang)
        lines.append(f"| {lang} | {g.valid.mean():.2f} | {ref if ref is not None else '-'} | {len(g)} |")
    lines += ["", "Differences to keep in mind: fp32 vs their bf16, one BOS vs their two, Redux-ok items only, "
              "max_new_tokens of this run. See docs/notes_for_lucas.md."]
    return "\n".join(lines) + "\n"


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    gens, scores = d["generations"], d["scores"]
    if not len(gens):
        sys.exit("no generations found")
    rng = np.random.default_rng(0)
    gens = compliance(gens)
    base = base_table(gens, scores) if len(scores) else pd.DataFrame()
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)
    out = out_dir(list(run_dirs))
    print("\n== Cells: base\n")
    print(base.to_string(index=False) if len(base) else "(no scores yet)")
    if len(scores):
        m = metrics(scores)
        it = intervention_table(m, early_curve(m), rng)
        print("\n== Mean dlogp by intervention (rows) x language/kind (columns)\n")
        print(it.pivot_table(index="intervention", columns=["lang", "kind"], values="dlogp").round(3).to_string())
        print("\n== All metric forms\n")
        print(it.to_string(index=False))
        it.to_csv(out / "cells_interventions.csv", index=False)
        base.to_csv(out / "cells_base.csv", index=False)
    (out / "resck_comparison.md").write_text(resck_note(base, gens), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
