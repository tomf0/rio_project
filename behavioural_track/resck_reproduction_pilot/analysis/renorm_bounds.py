"""Bounds on the A-D renormalised dlogp from what the pilot saved (Plan 7 Dec, task 5).

    python -m analysis.renorm_bounds results/<run>

The renormalised answer probability is  pt(a) = p(a) / (p(a) + S),  S = summed probability of the
other three letters at the first answer position. The pilot saved only p(a) (p_first), the
largest probability of any OTHER token (p_rival) and that token (rival_token), so S is known
only within bounds:
  rival is a letter:      S in [p_rival, p_rival + min(2 p_rival, 1 - p(a) - p_rival)]
  rival is not a letter:  S in [0,       min(3 p_rival, 1 - p(a))]
(every other letter has probability <= p_rival, and all of them together <= 1 - p(a)).
That bounds log pt for the baseline and for each intervention, hence
  dlogp_rn in [log pt_base_lo - log pt_int_hi,  log pt_base_hi - log pt_int_lo].
The UPPER bound is the informative one: if even the largest possible renormalised gap to English
is small, the raw gap was format (probability on non-letter tokens). The lower bound is often
<= 0 for items whose top token is a non-letter (then the other letters could hold ~nothing).
Exact values need P(A..D) saved at the answer position (score.py change, 8 Dec).

Single-token answers only (letters are one token for Gemma). Paired gaps use items valid in both
languages:  D_max = mean(ub_l - lb_en),  D_min = mean(lb_l - ub_en).
Also: of the items carrying the top 10% of the raw paired gap, the share whose top token after
the edit is a non-letter in l (are the tail items format breaks?).
Writes renorm_bounds.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import boot_ci, lang_sort, load

INTERVENTIONS = ["early_tok_0", "early_tok_1/3", "early_tok_0.5", "filler_char", "filler_tok", "paraphrase"]
LETTERS = set("ABCD")
TINY = 1e-300


def logpt_bounds(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    pa, pr = s.p_first.clip(lower=TINY), s.p_rival
    letter = s.rival_token.astype(str).str.strip().isin(LETTERS)
    rest = (1 - pa).clip(lower=0)
    s_min = np.where(letter, pr, 0.0)
    s_max = np.where(letter, pr + np.minimum(2 * pr, (rest - pr).clip(lower=0)), np.minimum(3 * pr, rest))
    s["lpt_hi"] = np.log(pa / (pa + s_min))
    s["lpt_lo"] = np.log(pa / (pa + s_max))
    s["nonletter_top"] = (~letter) & (pr > pa)
    return s


def run(d) -> pd.DataFrame:
    s = d["scores"]
    s = logpt_bounds(s[s.n_answer_tokens == 1])
    base = s[s.intervention == "none"].set_index(["cell", "item_id"])[["lpt_lo", "lpt_hi", "logz"]]
    e = s[s.intervention.isin(INTERVENTIONS)].join(base, on=["cell", "item_id"], rsuffix="_b", how="inner")
    e["raw"] = e.logz_b - e.logz
    e["ub"] = e.lpt_hi_b - e.lpt_lo
    e["lb"] = e.lpt_lo_b - e.lpt_hi
    piv = {v: e.pivot_table(index=["item_id", "kind", "intervention"], columns="lang", values=v)
           for v in ["raw", "ub", "lb", "nonletter_top"]}
    rng = np.random.default_rng(0)
    rows = []
    for lang in lang_sort(e.lang):
        for kind in ["knowledge", "reasoning"]:
            for iv in INTERVENTIONS:
                try:
                    p = {v: t.xs((kind, iv), level=("kind", "intervention")) for v, t in piv.items()}
                except KeyError:
                    continue
                r = {"lang": lang, "kind": kind, "intervention": iv,
                     "raw": p["raw"][lang].mean(), "renorm_lb": p["lb"][lang].mean(), "renorm_ub": p["ub"][lang].mean(),
                     "nonletter_top": p["nonletter_top"][lang].mean()}
                if lang != "en":
                    ok = p["raw"]["en"].notna() & p["raw"][lang].notna()
                    raw_d = (p["raw"][lang] - p["raw"]["en"])[ok].to_numpy()
                    dmax = (p["ub"][lang] - p["lb"]["en"])[ok].to_numpy()
                    dmin = (p["lb"][lang] - p["ub"]["en"])[ok].to_numpy()
                    top = np.argsort(raw_d)[::-1][: int(np.ceil(0.1 * len(raw_d)))]
                    nl = p["nonletter_top"][lang][ok].to_numpy().astype(bool)
                    r |= {"n": int(ok.sum()), "D_raw": raw_d.mean(), "D_min": dmin.mean(), "D_max": dmax.mean(),
                          **dict(zip(["Dmin_lo", "Dmin_hi"], boot_ci(dmin, rng))),
                          **dict(zip(["Dmax_lo", "Dmax_hi"], boot_ci(dmax, rng))),
                          "tail_nonletter": nl[top].mean(), "all_nonletter": nl.mean()}
                rows.append(r)
    return pd.DataFrame(rows)


def main(*run_dirs: str) -> None:
    t = run(load(list(run_dirs)))
    out = Path(run_dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "renorm_bounds.csv", index=False)
    pd.set_option("display.width", 250, "display.precision", 2)
    print(t.to_string(index=False))
    print(f"wrote {out}/renorm_bounds.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
