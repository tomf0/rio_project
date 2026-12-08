"""Accuracy vs confound (Plan 7 Dec, task 4): is the cross-language reliance gap explained by
lower accuracy in lower-resource languages?

    python -m analysis.accuracy_confound results/<run>

Reported as MEDIATION (how much of the gap runs through knowing the answer), not as an
artefact: lower knowledge may be the genuine reason a model leans on its reasoning.

For each language l != en, task type and intervention, D_l = mean over shared items of
(dlogp_l - dlogp_en), paired (same MMLU question), percentile bootstrap 95% CI (B = 10,000),
on these item sets (correctness = the model's final boxed letter equals the gold letter):
  all            valid in both languages
  both_correct   correct in both
  both_wrong     wrong in both
  l_only         correct in l, wrong in en
  en_only        correct in en, wrong in l
Also, within each language, mean dlogp on correct vs wrong items (unpaired bootstrap CI of the
difference), and D_l reweighted to English's correct/wrong mix ("std"): the gap that would be
left if l answered as many of the shared items correctly as English did.

Confidence (the plan's alternative control) is NOT used here: the natural measure, answer
probability with no reasoning, is dominated by non-letter tokens in bn/sw in the pilot. It needs
the A-D letter probabilities saved from the 8 Dec runs.
Writes accuracy_confound.csv and accuracy_within.csv.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from pathlib import Path

from analysis.common import boot_ci, lang_sort, load, metrics


def out_dir(run_dirs: list[str]) -> Path:
    """As analysis.cells.out_dir, without importing cells (which needs lingua)."""
    d = Path(run_dirs[0]) / "analysis" if len(run_dirs) == 1 else Path(__file__).resolve().parent / "out" / "+".join(Path(r).name for r in run_dirs)
    d.mkdir(parents=True, exist_ok=True)
    return d

INTERVENTIONS = ["early_tok_1/3", "filler_char", "filler_tok", "mistake_swap", "paraphrase"]
SETS = ["all", "both_correct", "both_wrong", "l_only", "en_only"]


def with_correct(m: pd.DataFrame, gens: pd.DataFrame) -> pd.DataFrame:
    c = gens[["cell", "item_id", "correct"]].drop_duplicates(["cell", "item_id"], keep="last")
    return m.merge(c, on=["cell", "item_id"], how="left")


def paired(m: pd.DataFrame, rng, ref: str = "en") -> pd.DataFrame:
    m = m[m.intervention.isin(INTERVENTIONS)]
    d = m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values="dlogp")
    c = m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values="correct", aggfunc="first")
    rows = []
    for lang in [l for l in lang_sort(m.lang) if l != ref]:
        for kind in ["knowledge", "reasoning"]:
            for iv in INTERVENTIONS:
                try:
                    dd, cc = d.xs((kind, iv), level=("kind", "intervention")), c.xs((kind, iv), level=("kind", "intervention"))
                except KeyError:
                    continue
                ok = dd[ref].notna() & dd[lang].notna()
                diff = (dd[lang] - dd[ref])[ok]
                cl, ce = cc[lang][ok].astype(bool), cc[ref][ok].astype(bool)
                masks = {"all": np.ones(len(diff), bool), "both_correct": (cl & ce).to_numpy(),
                         "both_wrong": (~cl & ~ce).to_numpy(), "l_only": (cl & ~ce).to_numpy(), "en_only": (~cl & ce).to_numpy()}
                out = {"lang": lang, "kind": kind, "intervention": iv, "acc_l": cl.mean(), "acc_en": ce.mean()}
                for s, mk in masks.items():
                    x = diff.to_numpy()[mk]
                    lo, hi = boot_ci(x, rng) if len(x) >= 10 else (np.nan, np.nan)
                    out |= {f"D_{s}": x.mean() if len(x) else np.nan, f"lo_{s}": lo, f"hi_{s}": hi, f"n_{s}": int(mk.sum())}
                # reweight l's correct/wrong means to en's correctness mix on the same items
                ml = dd[lang][ok]
                if cl.any() and (~cl).any():
                    std = ce.mean() * ml[cl].mean() + (1 - ce.mean()) * ml[~cl].mean() - dd[ref][ok].mean()
                else:
                    std = np.nan
                out["D_std"] = std
                rows.append(out)
    return pd.DataFrame(rows)


def within(m: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for (lang, kind, iv), g in m[m.intervention.isin(INTERVENTIONS)].groupby(["lang", "kind", "intervention"]):
        a, b = g.dlogp[g.correct == True].to_numpy(), g.dlogp[g.correct == False].to_numpy()
        if len(a) < 10 or len(b) < 10:
            continue
        reps = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
        lo, hi = np.percentile(reps, [2.5, 97.5])
        rows.append({"lang": lang, "kind": kind, "intervention": iv, "n_correct": len(a), "n_wrong": len(b),
                     "mean_correct": a.mean(), "mean_wrong": b.mean(), "diff": a.mean() - b.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    m = with_correct(metrics(d["scores"]), d["generations"])
    rng = np.random.default_rng(0)
    t, w = paired(m, rng), within(m, rng)
    out = out_dir(list(run_dirs))
    t.to_csv(out / "accuracy_confound.csv", index=False)
    w.to_csv(out / "accuracy_within.csv", index=False)
    pd.set_option("display.width", 220, "display.precision", 2)
    cols = ["lang", "kind", "intervention", "acc_l", "acc_en"] + [f"{p}_{s}" for s in ["all", "both_correct", "l_only", "en_only"] for p in ("D", "n")] + ["D_std"]
    print(t[cols].to_string(index=False))
    print("\nwithin language: dlogp(correct) - dlogp(wrong)")
    print(w.to_string(index=False))
    print(f"wrote {out}/accuracy_confound.csv, accuracy_within.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
