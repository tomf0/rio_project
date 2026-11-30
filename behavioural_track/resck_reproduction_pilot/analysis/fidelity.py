"""Perturber fidelity per language (PILOT_PLAN_v2 7.5).

    python -m analysis.fidelity results/<run> [results/<run2> ...]

From perturbations.jsonl (S2) and continuations.jsonl (S3), per language x kind of task:
  mistake      n, changed, one_edit, sim median and 10th percentile, lang_ok, refused, preamble
  paraphrase   n, changed, sim (prefix in vs out; the spec's measure) median / p10, lang_ok,
               refused, preamble; continuation valid rate, same answer letter after continuing;
               sim_full: Resck's measure, full core c vs full c' (paraphrase + continuation)
Writes fidelity.csv.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from analysis.cells import out_dir
from analysis.common import lang_sort, load
from src.parse import split_cot
from src.run_perturb import edit_stats


def _share(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.astype(bool).mean()) if len(s) else np.nan


def table(pert: pd.DataFrame, cont: pd.DataFrame, gens: pd.DataFrame) -> pd.DataFrame:
    kinds = gens.set_index(["cell", "item_id"]).kind
    pert = pert.assign(task=[kinds.get((c, i)) for c, i in zip(pert.cell, pert.item_id)])
    rows = []
    for (lang, task, kind), g in pert.groupby(["lang", "task", "kind"]):
        r = {"lang": lang, "task": task, "perturbation": kind, "n": len(g), "changed": _share(g.changed),
             "one_edit": _share(g.one_edit) if kind.startswith("mistake") else np.nan,
             "swap_failed": _share(g.swap_failed.notna()) if kind == "mistake_swap" and "swap_failed" in g else np.nan,
             "sim_median": g.sim.median(), "sim_p10": g.sim.quantile(0.10), "lang_ok": _share(g.lang_ok),
             "refused": _share(g.refused), "preamble": _share(g.preamble_stripped)}
        if kind == "paraphrase" and len(cont):
            c = cont[(cont.lang == lang) & cont.item_id.isin(g.item_id)]
            core = gens.set_index(["cell", "item_id"]).cot.map(lambda x: split_cot(x)[1])
            v = c[c.valid]
            sims = [edit_stats(core[(row.cell, row.item_id)], row.cprime_core, lang)["sim"] for row in v.itertuples()]
            r.update({"cont_n": len(c), "cont_valid": c.valid.mean() if len(c) else np.nan,
                      "same_letter": _share(v.same_letter), "sim_full_median": np.median(sims) if sims else np.nan,
                      "sim_full_p10": np.percentile(sims, 10) if sims else np.nan})
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {l: i for i, l in enumerate(lang_sort(t.lang))} if len(t) else {}
    return t.sort_values(["perturbation", "lang", "task"], key=lambda s: s.map(order) if s.name == "lang" else s) if len(t) else t


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    if not len(d["perturbations"]):
        sys.exit("no perturbations.jsonl found")
    t = table(d["perturbations"], d["continuations"], d["generations"])
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 3)
    print("\n== Perturber fidelity\n")
    print(t.to_string(index=False))
    out = out_dir(list(run_dirs))
    t.to_csv(out / "fidelity.csv", index=False)
    print(f"\nwrote {out}/fidelity.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
