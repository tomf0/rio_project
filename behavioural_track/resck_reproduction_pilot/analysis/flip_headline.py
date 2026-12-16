"""Headline flip-table counts by model and trail before \\boxed{ (paper table; Tom, 16 Dec).

    python -m analysis.flip_headline

Rows: model x trail (original = the trace's own whitespace before \\boxed{; fixed = "\\n\\n" for every row,
config/runpod_*_trailfix.yaml). Columns: cells (of 42) with Holm p < 0.05 and D > 0 / D < 0, per score form
(raw, renorm, calib), from each run's analysis/flip_table.csv (python -m analysis.flip_table <run> refine=1).
Refined: a cell re-run with 100,000 draws on three seeds (flip_refined.csv) counts as significant only if all three
Holm p are < 0.05; every other cell keeps its 20,000-draw Holm p. Both counts are written.
Qwen bn/sw/yo are selection-biased (valid n after the capped-but-valid exclusion: 258/115/183).
Writes results/gemma3_4b_trailfix/analysis/flip_headline_by_trail.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RUNS = [("Gemma-3-4B", "original", "gemma3_4b_main"), ("Gemma-3-4B", "fixed", "gemma3_4b_trailfix"),
        ("Qwen3-4B", "original", "qwen3_4b_main"), ("Qwen3-4B", "fixed", "qwen3_4b_trailfix")]
FORMS = ["raw", "renorm", "calib"]
KEY = ["form", "lang", "kind", "iv"]


def counts(run: str) -> dict:
    a = Path("results") / run / "analysis"
    T = pd.read_csv(a / "flip_table.csv")
    R = pd.read_csv(a / "flip_refined.csv") if (a / "flip_refined.csv").exists() else pd.DataFrame(columns=KEY)
    seeds = [c for c in R if c.startswith("p_holm_seed")]
    R["p_ref"] = R[seeds].max(axis=1) if seeds else pd.Series(dtype=float)
    T = T.merge(R[KEY + ["p_ref"]], on=KEY, how="left")
    T["sig_ref"] = T.p_ref.fillna(T.p_holm) < 0.05
    out = {}
    for f in FORMS:
        t = T[T.form == f]
        for col, tag in [("sig", "20k"), ("sig_ref", "refined")]:
            s = t[col].astype(bool)
            out[f"{f}_pos_{tag}"], out[f"{f}_neg_{tag}"] = int((s & (t.D > 0)).sum()), int((s & (t.D < 0)).sum())
    return out


def main() -> None:
    H = pd.DataFrame([{"model": m, "trail": t, "run": r, **counts(r)} for m, t, r in RUNS])
    out = Path("results/gemma3_4b_trailfix/analysis/flip_headline_by_trail.csv")
    H.to_csv(out, index=False)
    for tag in ["refined", "20k"]:
        print(f"== significant cells of 42 (Holm < 0.05), D>0 / D<0, {tag}")
        print(pd.DataFrame({f: [f"{a} / {b}" for a, b in zip(H[f"{f}_pos_{tag}"], H[f"{f}_neg_{tag}"])] for f in FORMS},
                           index=pd.MultiIndex.from_frame(H[["model", "trail"]])).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
