"""Exact A-D renormalised gaps to English from a re-scored run, next to the 7 Dec bounds (Ej's question).

    python -m analysis.renorm_exact results/<run> [results/<run with renorm_bounds.csv>]

Languages: every non-English language in the run. The 7 Dec bounds (renorm_bounds.csv) are computed on the
30 Nov pilot traces: they bound the pilot re-score; for another run they are only a reference (other traces,
other items), and within_bounds is then not a check.

Per language x kind x intervention, paired by item (items valid in both languages; letter-based forms
also need a letter answer in both):
  D_raw     mean(dlogp_l - dlogp_en)                 on the items where D_rn is defined (same items)
  D_rn      mean(dlogp_rn_l - dlogp_rn_en)           (exact; analysis/common.add_renormalised)
  share     D_rn / D_raw                             (share of the raw gap left after renormalising)
  D_flip / D_flip_letter   gap in the old flip Phi (any token) and in flip_letter (argmax over A-D changes)
  D_raw_all  the raw gap on all valid paired items (what the pilot tables showed), D_min/D_max the 7 Dec bounds
No definitions are new: every form comes from analysis/common.metrics. Writes renorm_exact.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import lang_sort, load, metrics

IVS = ["early_tok_0", "early_tok_1/3", "filler_char", "filler_tok", "paraphrase", "mistake_swap"]


def main(new_dir, bounds_dir=None):
    m = metrics(load([new_dir])["scores"])
    bp = Path(bounds_dir) / "analysis" / "renorm_bounds.csv" if bounds_dir else None
    bounds = pd.read_csv(bp) if bp and bp.exists() else pd.DataFrame(columns=["lang", "kind", "intervention", "D_min", "D_max"])
    langs = [l for l in lang_sort(m.lang) if l != "en"]
    rows = []
    for kind in ["knowledge", "reasoning"]:
        for iv in IVS:
            s = m[(m.kind == kind) & (m.intervention == iv)]
            w = {c: s.pivot_table(index="item_id", columns="lang", values=c) for c in ["dlogp", "dlogp_rn", "flip", "flip_letter"]}
            for lang in langs:
                if lang not in w["dlogp"]:
                    continue
                pair = lambda c: w[c][[lang, "en"]] if lang in w[c] else pd.DataFrame(columns=[lang, "en"])
                ok = pair("dlogp").notna().all(1) & pair("dlogp_rn").reindex(pair("dlogp").index).notna().all(1)
                d = lambda c, mask=None: (lambda x: (x[lang] - x["en"]).mean())(pair(c).dropna() if mask is None else pair(c).reindex(mask[mask].index))
                d_raw, d_rn = d("dlogp", ok), d("dlogp_rn", ok)
                b = bounds[(bounds.lang == lang) & (bounds.kind == kind) & (bounds.intervention == iv)]
                rows.append({"lang": lang, "kind": kind, "intervention": iv, "n": int(ok.sum()), "D_raw": d_raw, "D_rn": d_rn,
                             "share_left": d_rn / d_raw if d_raw else np.nan, "D_raw_all": d("dlogp"), "n_all": len(pair("dlogp").dropna()),
                             "D_min_7dec": b.D_min.iloc[0] if len(b) else np.nan, "D_max_7dec": b.D_max.iloc[0] if len(b) else np.nan,
                             "D_flip_old": d("flip"), "D_flip_letter": d("flip_letter"),
                             "flip_letter_l": pair("flip_letter")[lang].mean(), "flip_letter_en": pair("flip_letter")["en"].mean()})
    T = pd.DataFrame(rows)
    T["within_bounds"] = (T.D_rn >= T.D_min_7dec - 1e-9) & (T.D_rn <= T.D_max_7dec + 1e-9)
    out = Path(new_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "renorm_exact.csv", index=False)
    pd.set_option("display.width", 250, "display.precision", 3)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
