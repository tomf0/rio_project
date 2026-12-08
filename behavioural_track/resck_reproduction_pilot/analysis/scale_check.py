"""Scale check (Ej, 30/11): is the bn/sw reliance gap an artefact of the log scale?

    python -m analysis.scale_check results/<run>

With the full reasoning log z ~ 0 everywhere, so a scale difference must sit in log z' after the
edit. dlogp is unbounded: a drop from 1e-3 to 1e-7 adds 9 nats although both mean "the model no
longer picks this answer", so a few collapsed items can dominate a MEAN. If the gap is mostly
scale, it should shrink sharply on bounded and rank-based summaries. Per language l != en, task
type and intervention, on items valid in both languages (paired):
  mean_logz_int_*   mean log z' per language (the "10x" claim, directly)
  ratio_dlogp       mean dlogp_l / mean dlogp_en
  ratio_dp          mean dp_l / mean dp_en, dp = z - z' in [-1, 1] (Resck's raw metric, bounded)
  D_mean            mean paired difference in dlogp, bootstrap 95% CI
  D_median          median paired difference, bootstrap 95% CI
  D_trim10          10% trimmed mean of the paired difference
  P_l_gt_en         share of items where l moves more than en (ties count 1/2); 0.5 = no gap
  top10_share       share of the summed paired difference contributed by the top 10% of items
  floor_l, floor_en share of items where log z' hits the -25 floor
Writes scale_check.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import boot_ci, lang_sort, load, metrics

INTERVENTIONS = ["early_tok_0", "early_tok_1/3", "filler_char", "filler_tok", "paraphrase"]


def trim_mean(x, prop=0.1):
    x = np.sort(np.asarray(x, float))
    k = int(len(x) * prop)
    return x[k:len(x) - k].mean() if len(x) > 2 * k else np.nan


def table(m: pd.DataFrame, rng, ref: str = "en") -> pd.DataFrame:
    m = m[m.intervention.isin(INTERVENTIONS)]
    piv = {v: m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values=v)
           for v in ["dlogp", "dp", "logz_int", "floored"]}
    rows = []
    for lang in [l for l in lang_sort(m.lang) if l != ref]:
        for kind in ["knowledge", "reasoning"]:
            for iv in INTERVENTIONS:
                try:
                    p = {v: t.xs((kind, iv), level=("kind", "intervention")) for v, t in piv.items()}
                except KeyError:
                    continue
                ok = p["dlogp"][ref].notna() & p["dlogp"][lang].notna()
                a, b = p["dlogp"][lang][ok].to_numpy(), p["dlogp"][ref][ok].to_numpy()
                da, db = p["dp"][lang][ok].to_numpy(), p["dp"][ref][ok].to_numpy()
                diff = a - b
                pos = np.clip(np.sort(diff)[::-1], 0, None)
                top = int(np.ceil(0.1 * len(diff)))
                rows.append({
                    "lang": lang, "kind": kind, "intervention": iv, "n": int(ok.sum()),
                    "mean_logz_int_l": p["logz_int"][lang][ok].mean(), "mean_logz_int_en": p["logz_int"][ref][ok].mean(),
                    "dlogp_l": a.mean(), "dlogp_en": b.mean(), "ratio_dlogp": a.mean() / b.mean(),
                    "dp_l": da.mean(), "dp_en": db.mean(), "ratio_dp": da.mean() / db.mean(),
                    "D_mean": diff.mean(), **dict(zip(["mean_lo", "mean_hi"], boot_ci(diff, rng))),
                    "D_median": np.median(diff), **dict(zip(["med_lo", "med_hi"], boot_ci(diff, rng, b=4000, stat=np.median))),
                    "D_trim10": trim_mean(diff),
                    "P_l_gt_en": ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / len(diff),
                    "top10_share": diff[np.argsort(diff)[::-1][:top]].sum() / diff.sum() if diff.sum() > 0 else np.nan,
                    "floor_l": p["floored"][lang][ok].mean(), "floor_en": p["floored"][ref][ok].mean(),
                })
    return pd.DataFrame(rows)


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    m = metrics(d["scores"])
    m["floored"] = m.floored.astype(float)
    t = table(m, np.random.default_rng(0))
    out = Path(run_dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "scale_check.csv", index=False)
    pd.set_option("display.width", 250, "display.precision", 2)
    print(t.to_string(index=False))
    print(f"wrote {out}/scale_check.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
