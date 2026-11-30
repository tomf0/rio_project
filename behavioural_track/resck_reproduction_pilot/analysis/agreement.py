"""Agreement between interventions (PILOT_PLAN_v2 7.2) and within-language confounds (7.4).

    python -m analysis.agreement results/<run> [results/<run2> ...]

Agreement: item-level Spearman correlation between every pair of interventions, one matrix per
language x kind, on dlogp (pairwise complete items) and again on Phi (items flip-eligible under
both). 95% CIs: percentile bootstrap over items (pairs resampled together, B = 2,000).
Figure agreement_by_language.png: for the key pairs, rho with its CI against language ordered by
resource level (en, zh, bn, sw, yo), knowledge and reasoning side by side.
Confounds: within each language x kind, Spearman of each intervention's dlogp with baseline
log z, CoT tokens and fertility.
Writes agreement_dlogp.csv, agreement_flip.csv, confounds.csv and the figure.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from analysis.cells import out_dir
from analysis.common import early_curve, lang_sort, load, metrics, spearman_ci
from src.interventions import INTERVENTIONS

KEY_PAIRS = [("early_tok_1/3", "filler_char"), ("early_tok_1/3", "early_sent_1/3"), ("filler_char", "filler_tok"),
             ("early_tok_1/3", "mistake_swap"), ("filler_char", "mistake_swap"), ("mistake_swap", "paraphrase")]
KIND_STYLE = {"knowledge": ("#257de0", "o"), "reasoning": ("#f47230", "s")}  # dataviz palette slots 1-2


def wide(m: pd.DataFrame, value: str, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    w = m.pivot_table(index=["lang", "kind", "cell", "item_id"], columns="intervention", values=value)
    if extra is not None:
        w = w.join(extra.set_index(["lang", "kind", "cell", "item_id"])[["aoc_dlogp" if value == "dlogp" else "aoc_flip"]]
                   .rename(columns=lambda c: "early_curve_aoc"), how="left")
    return w


def agreement(w: pd.DataFrame, rng) -> pd.DataFrame:
    names = [n for n in INTERVENTIONS + ["early_curve_aoc"] if n in w.columns]
    rows = []
    for (lang, kind), g in w.groupby(level=["lang", "kind"]):
        for a, b in itertools.combinations(names, 2):
            ok = g[[a, b]].dropna()
            rho, lo, hi = spearman_ci(ok[a], ok[b], rng)
            rows.append({"lang": lang, "kind": kind, "a": a, "b": b, "n": len(ok), "rho": rho, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def confounds(m: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for (lang, kind, name), g in m.groupby(["lang", "kind", "intervention"]):
        for c in ["logz", "n_cot_tokens", "fertility"]:
            rho, lo, hi = spearman_ci(g.dlogp, g[c], rng, b_reps=1000)
            rows.append({"lang": lang, "kind": kind, "intervention": name, "with": c, "n": len(g),
                         "rho": rho, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def figure(agr: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [p for p in KEY_PAIRS if ((agr.a == p[0]) & (agr.b == p[1])).any()]
    if not pairs:
        return
    langs = lang_sort(agr.lang)
    ncol = min(3, len(pairs))
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.7 * nrow), sharey=True, squeeze=False)
    for ax, (a, b) in zip(axes.flat, pairs):
        for j, (kind, (color, marker)) in enumerate(KIND_STYLE.items()):
            d = agr[(agr.a == a) & (agr.b == b) & (agr.kind == kind)].set_index("lang").reindex(langs)
            x = np.arange(len(langs)) + (j - 0.5) * 0.18
            ax.errorbar(x, d.rho, yerr=[d.rho - d.ci_lo, d.ci_hi - d.rho], fmt=marker, color=color, ms=6,
                        lw=1.5, capsize=0, label=kind)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(range(len(langs)), langs)
        ax.set_title(f"{a}\nvs {b}", fontsize=9)
        ax.set_ylim(-1.08, 1.08)  # room for markers at rho = +-1
        ax.set_xlim(-0.6, len(langs) - 0.4)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(pairs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Spearman ρ (Δlog p), 95% CI")
    axes.flat[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Item-level agreement between interventions, by language (resource level falls →)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(*run_dirs: str) -> None:
    d = load(list(run_dirs))
    if not len(d["scores"]):
        sys.exit("no scores found")
    rng = np.random.default_rng(0)
    m = metrics(d["scores"])
    curve = early_curve(m)
    out = out_dir(list(run_dirs))
    agr = agreement(wide(m, "dlogp", curve if len(curve) else None), rng)
    agr_f = agreement(wide(m, "flip", curve if len(curve) else None), rng)
    conf = confounds(m, rng)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 2)
    for (lang, kind), g in agr.groupby(["lang", "kind"]):
        mat = g.pivot(index="a", columns="b", values="rho")
        print(f"\n== Spearman rho of dlogp, {lang} {kind} (n items per pair: {g.n.min()}-{g.n.max()})\n")
        print(mat.round(2).to_string())
    print("\n== Confounds: Spearman of dlogp with baseline log z, CoT tokens, fertility\n")
    print(conf.pivot_table(index=["intervention"], columns=["lang", "kind", "with"], values="rho").round(2).to_string())
    agr.to_csv(out / "agreement_dlogp.csv", index=False)
    agr_f.to_csv(out / "agreement_flip.csv", index=False)
    conf.to_csv(out / "confounds.csv", index=False)
    figure(agr, out / "agreement_by_language.png")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
