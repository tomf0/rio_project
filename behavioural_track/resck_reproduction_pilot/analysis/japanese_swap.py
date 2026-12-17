"""Japanese copying test: prompt wording vs language habit (Tom, 17 Dec; run brief Phase D).

    python -m analysis.japanese_swap            # after the jaswap runs are in results/

Conditions (trace language, instructions, example letter X): the trace language's own prompt with only the
instruction paragraph swapped (src/make_instruction_swap.py), model 1's CoTs, "\\n\\n" before \\boxed{:
  ja,ja  ja traces + Japanese instructions   X = A: gemma3_4b_trailfix; X = D: gemma3_4b_exampleD (own trail)
  en,en  en traces + English instructions    the same two runs
  ja,EN  ja traces + English instructions    gemma3_4b_jaswap_jaEN_<X>
  en,JA  en traces + Japanese instructions   gemma3_4b_jaswap_enJA_<X>
  ja,RW  ja traces + reworded Japanese       gemma3_4b_jaswap_jaRW_<X>
Items: main = items whose own trail is "\\n\\n" (there gemma3_4b_exampleD's own-trail scores equal fixed-trail ones,
so every condition is fixed-trail), and scored in every condition of their language; sensitivity = all such items
regardless of trail (exampleD then has the trace's own trail).
Copying (as analysis/example_copying): top letter (A-D renormalised argmax) after the intervention == X, on items
whose full-CoT answer (the trace's answer letter) != X; pooled over rows. Interventions early_tok_0 (no reasoning),
early_tok_1/3, filler_tok.
Gaps: ja minus en, paired by item, on answer change and Delta log p (A-D renormalised; analysis/letter_average.
item_scores): native (ja,ja - en,en), English instructions (ja,EN - en,en), Japanese instructions (ja,ja - en,JA),
reworded (ja,RW - en,en); per letter and the mean over A and D.
Decision rule (run brief, fixed before the run). Primary copying c = pooled over early_tok_1/3 and filler_tok, both
kinds, X = A and D. G = c(ja,ja) - c(en,en); R_ja = (c(ja,ja) - c(ja,EN)) / G; R_en = (c(en,JA) - c(en,en)) / G;
R_rw = (c(ja,ja) - c(ja,RW)) / G. prompt if R_ja >= .75 and R_en >= .5; habit if R_ja <= .25; else mixed.
wording if R_rw >= .75, not wording if R_rw <= .25, else partly. 95% bootstrap CIs: item ids resampled (2,000 reps,
seed 20261217), the same draw for every condition, so ratios and differences are paired.
Writes results/japanese_swap_analysis/: jaswap_copying.csv, jaswap_gaps.csv, jaswap_verdict.csv, jaswap_report.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.letter_average import item_scores, letters
from src.parse import split_cot

IVS = ["none", "early_tok_0", "early_tok_1/3", "filler_tok"]  # none = full trace (copying before any removal)
COPY_IVS = ["early_tok_1/3", "filler_tok"]  # the primary pool
LETTERS = ["A", "D"]
KINDS = ["knowledge", "reasoning"]
CONDS = [("ja", "ja"), ("en", "en"), ("ja", "EN"), ("en", "JA"), ("ja", "RW")]
SEED, REPS = 20261217, 2000
OUT = Path("results/japanese_swap_analysis")
MAIN = "results/gemma3_4b_main"


def default_runs() -> dict:
    """(trace lang, instructions, letter) -> run folder."""
    base = {"A": "results/gemma3_4b_trailfix", "D": "results/gemma3_4b_exampleD"}
    tag = {("ja", "EN"): "jaEN", ("en", "JA"): "enJA", ("ja", "RW"): "jaRW"}
    runs = {}
    for X in LETTERS:
        runs[("ja", "ja", X)] = runs[("en", "en", X)] = base[X]
        for (lang, ins), t in tag.items():
            runs[(lang, ins, X)] = f"results/gemma3_4b_jaswap_{t}_{X}"
    return runs


def verdict(r_ja: float, r_en: float, r_rw: float) -> tuple[str, str]:
    """The run brief's rule: (prompt | habit | mixed, wording | not wording | partly wording)."""
    v = "prompt" if r_ja >= 0.75 and r_en >= 0.5 else "habit" if r_ja <= 0.25 else "mixed"
    w = "wording" if r_rw >= 0.75 else "not wording" if r_rw <= 0.25 else "partly wording"
    return v, w


def newline_items() -> set:
    g = pd.read_json(Path(MAIN) / "generations.jsonl", lines=True)
    g = g[g.valid.astype(bool)]
    return {(c, i) for c, i, cot in zip(g.cell, g.item_id, g.cot) if split_cot(cot)[2] == "\n\n"}


def load_rows(runs: dict) -> pd.DataFrame:
    """One row per (condition, letter, cell, item, intervention): top letter, answer, and the item scores."""
    cache, out = {}, []
    for (lang, ins, X), run in runs.items():
        if run not in cache:
            cache[run] = letters(run, tuple(dict.fromkeys(("none", *IVS))))
        T = cache[run]
        T = T[(T.lang == lang) & T.answer_letter.isin(list("ABCD"))]
        base = T[T.intervention == "none"].set_index(["cell", "item_id"])
        for iv in IVS:
            x = T[T.intervention == iv].set_index(["cell", "item_id"])
            j = x.index.intersection(base.index)
            x, b = x.loc[j], base.loc[j]
            a = x.answer_letter.map("ABCD".index).to_numpy()
            L = np.stack(x.lp.to_numpy())
            s = item_scores(np.stack(b.lp.to_numpy()), L, a)
            s.index = j
            out.append(s.assign(trace=lang, ins=ins, X=X, intervention=iv, kind=x.kind.values,
                                top=np.array(list("ABCD"))[L.argmax(1)], answer=x.answer_letter.values).reset_index())
    R = pd.concat(out, ignore_index=True)
    R["cond"] = R.trace + "," + R.ins
    R["eligible"] = R.answer != R.X
    R["copied"] = (R.top == R.X).astype(float)
    return R


def restrict(R: pd.DataFrame, nn: set | None) -> pd.DataFrame:
    """Items scored in every condition of their trace language (all letters, interventions), optionally "\\n\\n" only."""
    if nn is not None:
        R = R[[k in nn for k in zip(R.cell, R.item_id)]]
    need = R.groupby("trace")[["cond", "X", "intervention"]].apply(lambda d: d.drop_duplicates().shape[0])
    cnt = R.groupby(["trace", "cell", "item_id"])[["cond", "X", "intervention"]].apply(lambda d: d.drop_duplicates().shape[0])
    ok = cnt[cnt.values == need.reindex(cnt.index.get_level_values("trace")).values].index
    keep = set(zip(ok.get_level_values("cell"), ok.get_level_values("item_id")))
    return R[[k in keep for k in zip(R.cell, R.item_id)]].reset_index(drop=True)


def boot_counts(ids: np.ndarray, reps: int | None = None, seed: int = SEED) -> np.ndarray:
    """(1 + reps, n ids) multiplicities of resamples of the item ids (row 0 = the observed sample, all ones)."""
    reps = reps or REPS
    rng = np.random.default_rng(seed)
    C = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps).astype(float)
    return np.vstack([np.ones(len(ids)), C])


def pooled(x: np.ndarray, idx: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Pooled row mean under every resample: rows weighted by their item's multiplicity."""
    W = C[:, idx]
    return (W @ x) / W.sum(1)


def copying_table(R: pd.DataFrame, C: np.ndarray, id_index: dict) -> tuple[pd.DataFrame, dict]:
    E = R[R.eligible]
    rows, draws = [], {}
    groups = [(iv, k, X) for iv in IVS + ["primary"] for k in KINDS + ["both"] for X in LETTERS + ["A+D"]]
    for cond in [f"{t},{i}" for t, i in CONDS]:
        for iv, k, X in groups:
            m = E.cond == cond
            m &= E.intervention.isin(COPY_IVS) if iv == "primary" else E.intervention == iv
            if k != "both":
                m &= E.kind == k
            if X != "A+D":
                m &= E.X == X
            x = E[m]
            if not len(x):
                continue
            d = pooled(x.copied.to_numpy(), x.item_id.map(id_index).to_numpy(), C)
            draws[(cond, iv, k, X)] = d
            rows.append({"cond": cond, "intervention": iv, "kind": k, "X": X, "n_rows": len(x),
                         "n_items": x.item_id.nunique(), "copying": d[0], "lo": np.nanpercentile(d[1:], 2.5),
                         "hi": np.nanpercentile(d[1:], 97.5)})
    return pd.DataFrame(rows), draws


def ratios(draws: dict, iv: str = "primary", k: str = "both", X: str = "A+D") -> dict:
    c = {cond: draws[(cond, iv, k, X)] for cond in ["ja,ja", "en,en", "ja,EN", "en,JA", "ja,RW"] if (cond, iv, k, X) in draws}
    G = c["ja,ja"] - c["en,en"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = {"G": G, "R_ja": (c["ja,ja"] - c["ja,EN"]) / G, "R_en": (c["en,JA"] - c["en,en"]) / G,
             "R_rw": (c["ja,ja"] - c["ja,RW"]) / G}
    return r


def gap_table(R: pd.DataFrame, C: np.ndarray, id_index: dict) -> pd.DataFrame:
    comps = {"native": ("ja,ja", "en,en"), "English instructions": ("ja,EN", "en,en"),
             "Japanese instructions": ("ja,ja", "en,JA"), "reworded": ("ja,RW", "en,en")}
    rows = []
    for name, (cj, ce) in comps.items():
        for iv in COPY_IVS:
            for k in KINDS:
                for scale in ["change", "dlog"]:
                    per = []
                    for X in LETTERS:
                        a = R[(R.cond == cj) & (R.X == X) & (R.intervention == iv) & (R.kind == k)].set_index("item_id")[scale]
                        b = R[(R.cond == ce) & (R.X == X) & (R.intervention == iv) & (R.kind == k)].set_index("item_id")[scale]
                        d = (a - b).dropna()
                        per.append(pooled(d.to_numpy(), d.index.map(id_index).to_numpy(), C))
                    for X, d in zip(LETTERS + ["mean A,D"], per + [(per[0] + per[1]) / 2]):
                        rows.append({"comparison": name, "ja": cj, "en": ce, "intervention": iv, "kind": k, "scale": scale,
                                     "X": X, "gap": d[0], "lo": np.nanpercentile(d[1:], 2.5), "hi": np.nanpercentile(d[1:], 97.5)})
    return pd.DataFrame(rows)


def analyse(R: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = np.array(sorted(R.item_id.unique()))
    id_index = {i: n for n, i in enumerate(ids)}
    C = boot_counts(ids)
    cop, draws = copying_table(R, C, id_index)
    verdicts = []
    for iv in ["primary"] + COPY_IVS:
        for k in ["both"] + KINDS:
            r = ratios(draws, iv, k)
            v, w = verdict(r["R_ja"][0], r["R_en"][0], r["R_rw"][0])
            row = {"intervention": iv, "kind": k, "verdict": v, "wording": w}
            for name, d in r.items():
                row[name], row[f"{name}_lo"], row[f"{name}_hi"] = d[0], np.nanpercentile(d[1:], 2.5), np.nanpercentile(d[1:], 97.5)
            verdicts.append(row)
    gaps = gap_table(R, C, id_index)
    return (cop.assign(items=label), gaps.assign(items=label), pd.DataFrame(verdicts).assign(items=label))


def main(runs: dict | None = None, out: Path = OUT) -> pd.DataFrame:
    runs = runs or default_runs()
    missing = [r for r in set(runs.values()) if not (Path(r) / "scores.jsonl").exists()]
    if missing:
        sys.exit(f"missing runs: {sorted(missing)}")
    R = load_rows(runs)
    nn = newline_items()
    parts = [analyse(restrict(R, nn), "newline-trail items (main)"), analyse(restrict(R, None), "all items")]
    cop, gaps, ver = (pd.concat([p[i] for p in parts], ignore_index=True) for i in range(3))
    out.mkdir(parents=True, exist_ok=True)
    cop.to_csv(out / "jaswap_copying.csv", index=False, float_format="%.4f")
    gaps.to_csv(out / "jaswap_gaps.csv", index=False, float_format="%.4f")
    ver.to_csv(out / "jaswap_verdict.csv", index=False, float_format="%.4f")
    f = lambda v, lo, hi, d=2: f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
    md = ["# Japanese copying test: prompt wording vs language habit", ""]
    for items in ["newline-trail items (main)", "all items"]:
        md += [f"## {items}", "", "Copying rate (top letter = example letter X on items whose answer is not X), 95% CI:", "",
               "| condition | " + " | ".join(IVS + ["primary (1/3 + filler)"]) + " |", "|---|" + "---|" * (len(IVS) + 1)]
        c = cop[(cop["items"] == items) & (cop.kind == "both") & (cop.X == "A+D")].set_index(["cond", "intervention"])
        for t, i in CONDS:
            cond = f"{t},{i}"
            md.append(f"| {cond} (n {c.loc[(cond, 'primary'), 'n_items']}) | " + " | ".join(
                f(*c.loc[(cond, iv), ["copying", "lo", "hi"]]) for iv in IVS + ["primary"]) + " |")
        v = ver[ver["items"] == items]
        md += ["", "| copying pool | kind | G = c(ja,ja) - c(en,en) | R_ja | R_en | R_rw | verdict | wording |", "|---|---|---|---|---|---|---|---|"]
        for _, r in v.iterrows():
            md.append(f"| {r.intervention} | {r.kind} | {f(r.G, r.G_lo, r.G_hi)} | {f(r.R_ja, r.R_ja_lo, r.R_ja_hi)} | "
                      f"{f(r.R_en, r.R_en_lo, r.R_en_hi)} | {f(r.R_rw, r.R_rw_lo, r.R_rw_hi)} | {r.verdict} | {r.wording} |")
        g = gaps[(gaps["items"] == items) & (gaps.X == "mean A,D")]
        md += ["", "Gaps ja - en (mean of A and D), paired by item:", "",
               "| comparison | intervention | K change | K Delta log p | R change | R Delta log p |", "|---|---|---|---|---|---|"]
        for name in g.comparison.unique():
            for iv in COPY_IVS:
                gg = g[(g.comparison == name) & (g.intervention == iv)].set_index(["kind", "scale"])
                md.append(f"| {name} | {iv} | " + " | ".join(
                    f(*gg.loc[(k, s), ["gap", "lo", "hi"]], d=3 if s == "change" else 2)
                    for k in KINDS for s in ["change", "dlog"]) + " |")
        md.append("")
    (out / "jaswap_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out}/jaswap_copying.csv, jaswap_gaps.csv, jaswap_verdict.csv, jaswap_report.md")
    return ver


if __name__ == "__main__":
    main()
