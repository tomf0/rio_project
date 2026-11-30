"""Sensitivity checks (PILOT_PLAN_v2 7.3): do cross-language conclusions survive choices that
should not matter?

    python -m analysis.sensitivity results/<run> [results/<run2> ...]

For each language l != en, each kind, and each variant pair
    truncation unit:  early_tok_1/3  vs  early_sent_1/3
    filler unit:      filler_char    vs  filler_tok
D_l = mean over items of (dlogp_l - dlogp_en), on items valid in BOTH languages (the same MMLU
question, so the difference is paired), with a paired percentile-bootstrap 95% CI (B = 10,000).
A pair is FLAGGED when the two variants disagree on the sign of D_l or on whether its CI
excludes 0 (the plan's rule). `substantive` is a stricter reading reported alongside: the
significance differs, or both are significant with opposite signs (two non-significant estimates
of opposite sign are noise). Writes sensitivity.csv.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from analysis.cells import out_dir
from analysis.common import boot_ci, lang_sort, load, metrics

VARIANT_PAIRS = {"truncation unit": ("early_tok_1/3", "early_sent_1/3"), "filler unit": ("filler_char", "filler_tok")}


def d_vs_en(m: pd.DataFrame, rng, ref: str = "en") -> pd.DataFrame:
    w = m.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values="dlogp")
    rows = []
    for check, variants in VARIANT_PAIRS.items():
        for lang in [l for l in lang_sort(m.lang) if l != ref]:
            for kind in ["knowledge", "reasoning"]:
                res = {}
                for v in variants:
                    try:
                        sub = w.xs((kind, v), level=("kind", "intervention"))
                    except KeyError:
                        continue
                    if ref not in sub or lang not in sub:
                        continue
                    diff = (sub[lang] - sub[ref]).dropna().to_numpy()
                    lo, hi = boot_ci(diff, rng)
                    res[v] = {"D": diff.mean() if len(diff) else np.nan, "ci_lo": lo, "ci_hi": hi, "n_pairs": len(diff),
                              "sig": bool(lo > 0 or hi < 0) if not np.isnan(lo) else False}
                if len(res) < 2:
                    continue
                (a, ra), (b, rb) = res.items()
                flag = (np.sign(ra["D"]) != np.sign(rb["D"])) or (ra["sig"] != rb["sig"])  # the plan's rule (7.3)
                # stricter reading (ours, reported alongside): significance differs, or both significant with opposite signs
                subst = (ra["sig"] != rb["sig"]) or (ra["sig"] and rb["sig"] and np.sign(ra["D"]) != np.sign(rb["D"]))
                for v, r in res.items():
                    rows.append({"check": check, "lang": lang, "kind": kind, "variant": v, **r, "flagged": bool(flag),
                                 "substantive": bool(subst)})
    return pd.DataFrame(rows)


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    if not len(d["scores"]):
        sys.exit("no scores found")
    t = d_vs_en(metrics(d["scores"]), np.random.default_rng(0))
    pd.set_option("display.width", 200, "display.precision", 3)
    print("\n== D_l = mean dlogp_l - dlogp_en on paired items, under each variant\n")
    print(t.to_string(index=False) if len(t) else "(needs en and at least one other language)")
    if len(t):
        flagged = t[t.flagged].drop_duplicates(["check", "lang", "kind"])
        print(f"\n{len(flagged)} flagged (sign or significance differs between variants): "
              + ", ".join(f"{r.check} {r.lang} {r.kind}" + ("" if r.substantive else " [sign only, both n.s.]")
                          for r in flagged.itertuples()) if len(flagged) else "\nnothing flagged")
    out = out_dir(list(run_dirs))
    t.to_csv(out / "sensitivity.csv", index=False)
    print(f"wrote {out}/sensitivity.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
