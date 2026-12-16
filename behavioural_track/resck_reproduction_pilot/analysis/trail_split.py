"""Raw and format results split by the trail before \\boxed{ (Tom, 16 Dec: trail confound, option 2).

    python -m analysis.trail_split results/<run> [B=20000]

The scored context after a cut is lead + c' + trail + "\\boxed{", where trail is the whitespace the trace wrote
before its own final box (src/run_score.py). A trail with a newline puts the box on its own line (an answer
slot); a trail without one ("" or " ") puts it inline, and after a mid-sentence cut the model then continues the
sentence inside the box. Qwen3-4B writes the box inline in 30% of English traces (47% of knowledge), Gemma in
about 6% in every language, so Qwen's raw scores and format terms (raw - renormalised) are confounded.
  (a) per language x kind x intervention: share of inline trails; mean raw, format and renormalised drop on
      inline vs newline items -> <run>/analysis/trail_means.csv
  (b) the flip table (analysis/flip_table.py: 42 cells, Holm per form) on all pairs and on pairs where BOTH the
      language's and the English item have a newline trail -> <run>/analysis/flip_by_trail.csv
Headline results stay on the renormalised and calibrated forms. The fix that removes the confound by design
(a fixed "\\n\\n" for every row: src/config.py fixed_trail) is prepared but not yet run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER, load
from analysis.flip_table import B_PERM, FORMS, cell_tests, table_metrics
from src.parse import split_cot


def with_trail(run: str | Path) -> pd.DataFrame:
    d = load([run])
    g = d["generations"]
    g = g.assign(newline=["\n" in split_cot(c)[2] for c in g.cot])[["cell", "item_id", "newline"]]
    m = table_metrics(run, d["scores"]).merge(g, on=["cell", "item_id"])
    m["fmt"] = m.dlogp - m.dlogp_rn
    return m


def trail_means(m: pd.DataFrame) -> pd.DataFrame:
    a = m.groupby(["lang", "kind", "intervention", "newline"]).agg(n=("fmt", "size"), raw=("dlogp", "mean"),
                                                                     fmt=("fmt", "mean"), rn=("dlogp_rn", "mean"))
    a = a.unstack("newline")
    a.columns = [f"{c}_{'newline' if nl else 'inline'}" for c, nl in a.columns]
    a.insert(0, "inline_share", a.n_inline.fillna(0) / (a.n_inline.fillna(0) + a.n_newline))
    return a.reindex(LANG_ORDER, level="lang")


def main(run: str, *opts: str) -> None:
    B = int(dict(a.split("=", 1) for a in opts).get("B", B_PERM))
    m = with_trail(run)
    out = Path(run) / "analysis"
    out.mkdir(exist_ok=True)
    a = trail_means(m)
    a.to_csv(out / "trail_means.csv")
    T = pd.concat([cell_tests(m, B).assign(subset="all"), cell_tests(m, B, require="newline").assign(subset="both newline")])
    T.to_csv(out / "flip_by_trail.csv", index=False)
    pd.set_option("display.width", 220)
    print("(a) early_tok_1/3, means by trail (format = raw - renormalised):")
    print(a.xs("early_tok_1/3", level="intervention").round(2).to_string())
    print("\n(b) significant cells D>0 | D<0 (Holm over 42 per subset x form):")
    for (subset, form), t in T.groupby(["subset", "form"]):
        print(f"  {subset:13s} {form:7s} {int((t.sig & (t.D > 0)).sum())} | {int((t.sig & (t.D < 0)).sum())}"
              f"  (median n {t.n.median():.0f})")
    W = T.pivot_table(index=["lang", "kind", "iv"], columns=["form", "subset"], values="D")
    P = T.pivot_table(index=["lang", "kind", "iv"], columns=["form", "subset"], values="p_holm")
    show = W[(P < 0.05).any(axis=1)]
    star = show.round(2).astype(str) + np.where(P.loc[show.index] < .05, "*", "")
    print("\ncells significant in any form/subset (D; * = Holm p < .05):")
    print(star[[(f, s) for f in FORMS for s in ["all", "both newline"]]].to_string())
    print(f"wrote {out}/trail_means.csv, flip_by_trail.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
