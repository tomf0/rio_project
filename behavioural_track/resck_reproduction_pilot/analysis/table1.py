"""Table 1 for the paper (Tom, 17 Dec): gaps to English, fixed trail, both models.

    python -m analysis.table1

Interventions: early_tok_1/3 and filler_tok (the two removal metrics scored under all four example letters), plus
paraphrase - regeneration (Gemma). Scales (analysis/letter_average.item_scores; a = the trace's own answer letter,
A-D renormalised): answer-change rate (main), probability drop, Delta log p. Gap = mean over items of
(score_lang - score_en), paired by item; 95% CI = paired bootstrap (10,000); Holm over the 7 languages x 2
interventions of each model x kind x scale (two-sided sign-flip permutation, 20,000 draws); "*" Holm p < .05.
Columns per gap:
  gap      the \\boxed{A} prompt, fixed "\\n\\n" trail (gemma3_4b_trailfix, qwen3_4b_trailfix)
  spread   range (max - min) of the gap across the example letters A-D, and letter avg = the gap on the letter-
           averaged distribution (analysis/letter_average). Gemma only, and with the trace's own trail: the B/C/D
           runs exist only with it (gemma3_4b_main + exampleB/C/D), on items scored in all four. Qwen: pending
           (qwen3_4b_examples).
  ws       whitespace effect = gap(fixed trail) - gap(own trail), \\boxed{A}, same items, with a 95% CI
Paraphrase - regeneration (Gemma; the main and regen_placebo runs, own trail): per item, paraphrase's score minus
the regeneration placebo's, then the gap to English; Holm over the 7 languages per kind x scale.
Qwen bn/sw/yo: cap-selected (valid n after the capped-but-valid exclusion 258/115/183), marked "(cap)".
Delta log p is on the A-D renormalised distribution (= dlogp_rn), like the other two scales.
Writes results/gemma3_4b_trailfix/analysis/table1.csv (long) and table1.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import LANG_ORDER
from analysis.letter_average import (KEY, SCALES, letter_average, letters, scored)
from analysis.significance import SEED, holm, level_p, rng_for

GAP_IVS = ["early_tok_1/3", "filler_tok"]
KINDS = ["knowledge", "reasoning"]
MODELS = {
    "Gemma-3-4B": dict(fixed="results/gemma3_4b_trailfix", orig="results/gemma3_4b_main",
                       letters={"A": "results/gemma3_4b_main", "B": "results/gemma3_4b_exampleB",
                                "C": "results/gemma3_4b_exampleC", "D": "results/gemma3_4b_exampleD"},
                       regen="results/gemma3_4b_regen_placebo"),
    "Qwen3-4B": dict(fixed="results/qwen3_4b_trailfix", orig="results/qwen3_4b_main", letters=None, regen=None),
}
CAP = {"Qwen3-4B": {"bn", "sw", "yo"}}
B_PERM, B_BOOT = 20_000, 10_000
OUT = Path("results/gemma3_4b_trailfix/analysis")
SCALE_NAMES = {"change": "answer-change rate", "pdrop": "probability drop",
               "dlog": "Delta log p, A–D renormalised (nats)"}  # = dlogp_rn exactly (checked 17 Dec); not raw


def gap_table(S: pd.DataFrame, label: str, ivs: list[str], holm_by=("kind", "scale"), B: int = B_PERM,
              boot: bool = True) -> pd.DataFrame:
    rows = []
    for kind in KINDS:
        for iv in ivs:
            x = S[(S.kind == kind) & (S.intervention == iv)]
            for scale in SCALES:
                w = x.pivot_table(index="item_id", columns="lang", values=scale)
                for lang in [lg for lg in LANG_ORDER[1:] if lg in w.columns]:
                    d = (w[lang] - w["en"]).dropna().to_numpy()
                    key = f"table1|{label}|{scale}|{lang}|{kind}|{iv}"
                    r = {"set": label, "kind": kind, "intervention": iv, "lang": lang, "scale": scale, "n": len(d),
                         "gap": d.mean() if len(d) else np.nan}
                    if B and len(d) > 1:
                        r["p"] = level_p(d, B, rng_for(SEED, key))
                    if boot and len(d) > 1:
                        g = rng_for(SEED + 1, key)
                        r["lo"], r["hi"] = np.percentile(d[g.integers(0, len(d), (B_BOOT, len(d)))].mean(1), [2.5, 97.5])
                    rows.append(r)
    G = pd.DataFrame(rows)
    if "p" in G:
        G["p_holm"] = np.nan
        for _, idx in G.groupby(list(holm_by)).groups.items():
            G.loc[idx, "p_holm"] = holm(G.loc[idx, "p"].to_numpy())
    return G


def diff_scores(S1: pd.DataFrame, S2: pd.DataFrame, iv_out: str | None = None) -> pd.DataFrame:
    """Per item S1 - S2 on the scales (same cell, item, intervention unless iv_out renames both)."""
    k = KEY + (["intervention"] if iv_out is None else [])
    M = S1.merge(S2[k + SCALES], on=k, suffixes=("", "_2"))
    for s in SCALES:
        M[s] = M[s] - M[f"{s}_2"]
    if iv_out:
        M["intervention"] = iv_out
    return M[KEY + ["intervention", "lang", "kind"] + SCALES]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for model, cfg in MODELS.items():
        S_fix, S_orig = scored(letters(cfg["fixed"])), scored(letters(cfg["orig"]))
        parts.append(gap_table(S_fix, "gap", GAP_IVS).assign(model=model))
        parts.append(gap_table(diff_scores(S_fix, S_orig), "ws", GAP_IVS, B=0).assign(model=model))
        if cfg["letters"]:
            T = {X: letters(r) for X, r in cfg["letters"].items()}
            Ss = {X: scored(t) for X, t in T.items()}
            common = set.intersection(*[set(zip(s.cell, s.item_id)) for s in Ss.values()])
            keep = lambda s: s[[k in common for k in zip(s.cell, s.item_id)]]
            for X, s in Ss.items():
                parts.append(gap_table(keep(s), f"letter {X}", GAP_IVS, B=0, boot=False).assign(model=model))
            parts.append(gap_table(keep(scored(letter_average(T))), "letter avg", GAP_IVS).assign(model=model))
        if cfg["regen"]:
            P = scored(letters(cfg["orig"], ("none", "paraphrase")), ["paraphrase"])
            R = scored(letters(cfg["regen"], ("none", "regen_placebo")), ["regen_placebo"])
            PR = diff_scores(P.drop(columns="intervention"), R.drop(columns="intervention"), "paraphrase - regen")
            parts.append(gap_table(PR, "gap", ["paraphrase - regen"]).assign(model=model))
    L = pd.concat(parts, ignore_index=True)
    L["sig"] = L.p_holm < 0.05
    L.to_csv(OUT / "table1.csv", index=False, float_format="%.4f")

    def fmt(v, d=2, sign=True):
        return "–" if pd.isna(v) else (f"{v:+.{d}f}" if sign else f"{v:.{d}f}")

    def cell(model, kind, iv, lang, scale, d):
        get = lambda s: L[(L.model == model) & (L.kind == kind) & (L.intervention == iv) & (L.lang == lang)
                          & (L.scale == scale) & (L.set == s)]
        g, w, a = get("gap"), get("ws"), get("letter avg")
        out = {}
        out["gap [CI]"] = (f"{fmt(g.gap.iloc[0], d)}{'*' if g.sig.iloc[0] else ''} [{fmt(g.lo.iloc[0], d)}, "
                           f"{fmt(g.hi.iloc[0], d)}]") if len(g) else "–"
        lv = [get(f"letter {X}").gap for X in "ABCD"]
        if all(len(v) for v in lv):
            vals = [v.iloc[0] for v in lv]
            out["spread A–D"] = f"{fmt(max(vals) - min(vals), d, False)} ({fmt(min(vals), d)} to {fmt(max(vals), d)})"
            out["letter avg"] = f"{fmt(a.gap.iloc[0], d)}{'*' if a.sig.iloc[0] else ''}"
        else:
            out["spread A–D"], out["letter avg"] = "pending", "pending"
        out["ws"] = f"{fmt(w.gap.iloc[0], d)} [{fmt(w.lo.iloc[0], d)}, {fmt(w.hi.iloc[0], d)}]" if len(w) else "–"
        return out

    md = ["# Table 1: gaps to English (language minus English, paired by item)", "",
          "Fixed \"\\n\\n\" trail before \\boxed{, \\boxed{A} prompt; 95% paired-bootstrap CI; * Holm p < .05 "
          "(7 languages x 2 interventions per model x kind x scale). spread A–D and letter avg: Gemma, own trail "
          "(the B/C/D runs exist only with it); Qwen pending (qwen3_4b_examples). ws = fixed minus own trail. "
          "Qwen bn/sw/yo (cap) are selected by the 2,048-token cap. All three scales use the A–D renormalised "
          "letter distribution, so Delta log p here is dlogp_rn, not the raw log z difference.", "",
          "Trail footnote (17 Dec): the A–D spread uses each trace's own trail. On the items where both the language's "
          "and English's own trail is \"\\n\\n\" (own = fixed; pairs kept, knowledge / reasoning: es 373/323, "
          "zh 352/305, ja 298/299, ar 344/316, bn 114/126, sw 274/241, yo 137/79) the spreads are unchanged (median "
          "ratio 1.01–1.08 per kind x scale); ja knowledge early_tok_1/3 Delta log p spread 2.90 -> 2.35 nats "
          "(-0.84 to +1.51).", ""]
    for scale in SCALES:
        d = 3 if scale != "dlog" else 2
        for iv in GAP_IVS:
            md += [f"## {SCALE_NAMES[scale]}, {iv}", ""]
            hdr = ["model", "lang"] + [f"{k[0].upper()} {c}" for k in KINDS for c in ["gap [CI]", "spread A–D", "letter avg", "ws"]]
            md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            for model in MODELS:
                for lang in LANG_ORDER[1:]:
                    c = [cell(model, k, iv, lang, scale, d) for k in KINDS]
                    name = lang + (" (cap)" if lang in CAP.get(model, set()) else "")
                    md.append("| " + " | ".join([model, name] + [x[col] for x in c for col in
                                                                  ["gap [CI]", "spread A–D", "letter avg", "ws"]]) + " |")
            md.append("")
    md += ["## Paraphrase − regeneration (Gemma, own trail)", "",
           "| lang | " + " | ".join(f"{k[0].upper()} {SCALE_NAMES[s]}" for k in KINDS for s in SCALES) + " |",
           "|" + "---|" * (1 + 2 * len(SCALES))]
    for lang in LANG_ORDER[1:]:
        vals = []
        for kind in KINDS:
            for scale in SCALES:
                g = L[(L.model == "Gemma-3-4B") & (L.intervention == "paraphrase - regen") & (L.kind == kind)
                      & (L.lang == lang) & (L.scale == scale) & (L.set == "gap")]
                dd = 3 if scale != "dlog" else 2
                vals.append(f"{fmt(g.gap.iloc[0], dd)}{'*' if g.sig.iloc[0] else ''} [{fmt(g.lo.iloc[0], dd)}, {fmt(g.hi.iloc[0], dd)}]")
        md.append(f"| {lang} | " + " | ".join(vals) + " |")
    (OUT / "table1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {OUT}/table1.csv, table1.md")


if __name__ == "__main__":
    main()
