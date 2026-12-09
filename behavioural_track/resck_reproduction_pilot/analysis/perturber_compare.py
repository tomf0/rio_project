"""Perturber check: Haiku (main run) vs Sonnet (subset run) on the same traces, paired by item.

    python -m analysis.perturber_compare results/<haiku run> results/<sonnet subset run>

Items: the subset (subset_items.json in the Sonnet run). Interventions: paraphrase, mistake_swap.
Paired: an (item, language, intervention) is used only if BOTH perturbers have a scored, non-excluded row
(perturb_exclude.jsonl in either run drops it from both). For gaps to English the item must also be paired
in English. Each run's own baseline is used (same traces; the baselines should agree, checked below).

Per language x kind (knowledge, reasoning, all) x intervention:
  n, mean dlogp / dlogp_rn / flip_letter under Haiku (H) and Sonnet (S), diff S - H with a bootstrap CI;
  D_H, D_S: gap to English (mean over items of x_l - x_en) under each perturber, and D_S - D_H with a CI.
No definitions are new (analysis/common.metrics). Writes <sonnet run>/analysis/perturber_compare.csv and
perturber_coverage.csv (refusals / exclusions per perturber on the subset, before pairing).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import boot_ci, lang_sort, load, metrics

IVS = ["paraphrase", "mistake_swap"]
METRICS = ["dlogp", "dlogp_rn", "flip_letter"]
KEY = ["cell", "item_id", "intervention"]


def run_metrics(d, items):
    data = load([d])
    m = metrics(data["scores"])
    m = m[m.item_id.isin(items) & m.intervention.isin(IVS)]
    return m, data["perturbations"]


def main(haiku_dir, sonnet_dir):
    items = set(json.load(open(Path(sonnet_dir) / "subset_items.json"))["item_ids"])
    mh, ph = run_metrics(haiku_dir, items)
    ms, ps = run_metrics(sonnet_dir, items)
    cols = KEY + ["lang", "kind", "logz"] + METRICS
    j = mh[cols].merge(ms[cols], on=KEY, suffixes=("_H", "_S"))
    j = j[j.dlogp_H.notna() & j.dlogp_S.notna()].rename(columns={"lang_H": "lang", "kind_H": "kind"})
    base_diff = (j.logz_H - j.logz_S).abs().max()
    print(f"[pairs] {len(j)} paired rows; max |baseline logz H - S| = {base_diff:.2e} (same traces)")
    rng = np.random.default_rng(0)
    rows = []
    for iv in IVS:
        for kind in ["knowledge", "reasoning", "all"]:
            s = j[(j.intervention == iv) & ((j.kind == kind) if kind != "all" else True)]
            for lang in lang_sort(s.lang):
                x = s[s.lang == lang].set_index("item_id")
                e = s[s.lang == "en"].set_index("item_id")
                r = {"intervention": iv, "kind": kind, "lang": lang, "n": len(x)}
                for mt in METRICS:
                    h, so = x[f"{mt}_H"], x[f"{mt}_S"]
                    ok = h.notna() & so.notna()
                    dd = (so - h)[ok].to_numpy()
                    lo, hi = boot_ci(dd, rng) if len(dd) > 1 else (np.nan, np.nan)
                    r |= {f"{mt}_H": h[ok].mean(), f"{mt}_S": so[ok].mean(), f"{mt}_S_minus_H": dd.mean() if len(dd) else np.nan,
                          f"{mt}_S_minus_H_lo": lo, f"{mt}_S_minus_H_hi": hi}
                    if lang == "en":
                        continue
                    both = x.index.intersection(e.index)
                    g = pd.DataFrame({"H": x.loc[both, f"{mt}_H"] - e.loc[both, f"{mt}_H"],
                                      "S": x.loc[both, f"{mt}_S"] - e.loc[both, f"{mt}_S"]}).dropna()
                    dd = (g.S - g.H).to_numpy()
                    lo, hi = boot_ci(dd, rng) if len(dd) > 1 else (np.nan, np.nan)
                    r |= {f"D_{mt}_n": len(g), f"D_{mt}_H": g.H.mean(), f"D_{mt}_S": g.S.mean(),
                          f"D_{mt}_S_minus_H": dd.mean() if len(dd) else np.nan, f"D_{mt}_S_minus_H_lo": lo, f"D_{mt}_S_minus_H_hi": hi}
                rows.append(r)
    T = pd.DataFrame(rows)
    cov = []
    for name, p in [("haiku", ph), ("sonnet", ps)]:
        p = p[p.item_id.isin(items) & p.kind.isin(IVS)].copy()
        p["lang"] = p.cell.str.split("-").str[-1]
        p["excluded"] = p["excluded"] if "excluded" in p else False
        for (lang, kind), g in p.groupby(["lang", "kind"]):
            cov.append({"perturber": name, "lang": lang, "kind": kind, "n": len(g), "refused_flag": int(g.refused.fillna(False).sum()),
                        "excluded": int(g.excluded.fillna(False).sum()), "empty": int((g.output.fillna("").str.strip() == "").sum())})
    C = pd.DataFrame(cov)
    out = Path(sonnet_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "perturber_compare.csv", index=False)
    C.to_csv(out / "perturber_coverage.csv", index=False)
    pd.set_option("display.width", 250, "display.precision", 3, "display.max_columns", 40)
    show = ["intervention", "kind", "lang", "n", "dlogp_H", "dlogp_S", "dlogp_S_minus_H", "D_dlogp_H", "D_dlogp_S",
            "D_dlogp_S_minus_H", "D_dlogp_S_minus_H_lo", "D_dlogp_S_minus_H_hi", "D_dlogp_rn_H", "D_dlogp_rn_S"]
    print(T[T.kind == "all"][show].to_string(index=False))
    print(C.pivot_table(index=["kind", "lang"], columns="perturber", values=["excluded", "n"]).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
