"""Sentence splitter version 1 vs 2 on a scored run's traces (run brief 15 Dec, task A1).

    python -m analysis.splitter_compare results/gemma3_4b_main

Version 2 joins a piece that is only an option label ("* **A.") to the next sentence (src/interventions.py).
For every early_sent_1/3 row in <run>/scores.jsonl (the traces actually scored, data/exclusions.csv applied)
it rebuilds the trace's tokens as run_score.build_pieces does and recomputes the cut under both versions.
Check first: the version-1 k must equal the stored k on every row (the script stops otherwise).
Nothing is re-scored: this records how much the fix would move model 1's sentence cut.

Per language (trace language): median sentences per trace (v1, v2), share of v1 "sentences" that are bare
labels, share of cuts ending on a bare label (v1, v2), how many cut positions k move and by how much
(tokens), and how many traces have S < 3 (cut = 0, the no-CoT point).
Writes <run>/analysis/splitter_compare.csv (per language) and splitter_compare_items.csv (per trace).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from analysis.common import load_exclusions
from src.interventions import is_option_label, sentence_spans
from src.run_score import build_pieces


def cut(tt, version: int) -> tuple[int, int, bool]:
    """(S, k, cut ends on a bare label) under splitter `version`: cut_point's rule for early_sent_1/3."""
    spans = sentence_spans(tt.core, join_labels=version == 2)
    m = len(spans) // 3
    if m == 0:
        return len(spans), 0, False
    s, e = spans[m - 1]
    on_label = is_option_label(tt.core[s:e].split("\n")[-1])
    return len(spans), sum(1 for x in tt.core_ends if x <= e), on_label


def label_pieces(core: str) -> int:
    return sum(is_option_label(core[s:e].split("\n")[-1]) for s, e in sentence_spans(core, join_labels=False))


def main(run_dir: str) -> int:
    from transformers import AutoTokenizer

    run = Path(run_dir)
    excl = load_exclusions()
    stored = {}
    with open(run / "scores.jsonl", encoding="utf-8") as f:
        for line in f:
            if '"early_sent_1/3"' not in line:  # cheap pre-filter on a 100+ MB file
                continue
            r = json.loads(line)
            if r["intervention"] == "early_sent_1/3":
                stored[(r["cell"], r["item_id"])] = r["k"]  # last row per key, as analysis/common.load
    gens = {}
    with open(run / "generations.jsonl", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            gens[(g["cell"], g["item_id"])] = g
    model = next(iter(gens.values()))["model"]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

    rows = []
    for (cell, item), k_stored in stored.items():
        lang = cell.split("-")[-1]
        if (item, lang) in excl:
            continue
        g = gens[(cell, item)]
        tt = build_pieces(g, tok).tt
        (s1, k1, lab1), (s2, k2, lab2) = cut(tt, 1), cut(tt, 2)
        rows.append({"cell": cell, "lang": g["trace_lang"], "item_id": item, "kind": g["kind"], "k_stored": k_stored,
                     "S_v1": s1, "S_v2": s2, "label_pieces_v1": label_pieces(tt.core),
                     "k_v1": k1, "k_v2": k2, "n_core": tt.n_core, "cut_on_label_v1": lab1, "cut_on_label_v2": lab2})
    d = pd.DataFrame(rows)
    bad = d[d.k_v1 != d.k_stored]
    if len(bad):
        print(bad.head(20).to_string())
        sys.exit(f"STOP: version-1 k differs from the stored k on {len(bad)} of {len(d)} rows")
    print(f"check passed: version-1 k equals the stored k on all {len(d)} early_sent_1/3 rows")

    d["dk"] = d.k_v2 - d.k_v1
    moved = d.dk != 0

    def summary(x: pd.DataFrame) -> pd.Series:
        mv = x[x.dk != 0]
        return pd.Series({
            "n_traces": len(x),
            "median_S_v1": x.S_v1.median(), "median_S_v2": x.S_v2.median(),
            "label_share_v1": x.label_pieces_v1.sum() / x.S_v1.sum(),
            "cut_on_label_v1": x.cut_on_label_v1.mean(), "cut_on_label_v2": x.cut_on_label_v2.mean(),
            "n_k_moved": len(mv), "share_k_moved": len(mv) / len(x),
            "n_k_earlier": int((mv.dk < 0).sum()), "n_k_later": int((mv.dk > 0).sum()),
            "median_abs_dk_moved": mv.dk.abs().median() if len(mv) else 0,
            "median_abs_dk_frac_moved": (mv.dk.abs() / mv.n_core).median() if len(mv) else 0,
            "n_S_lt3_v1": int((x.S_v1 < 3).sum()), "n_S_lt3_v2": int((x.S_v2 < 3).sum()),
        })

    order = ["en", "es", "zh", "ja", "ar", "bn", "sw", "yo"]
    T = d.groupby("lang").apply(summary, include_groups=False)
    T = T.reindex([l for l in order if l in T.index] + [l for l in T.index if l not in order])
    T.loc["all"] = summary(d)
    out = run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "splitter_compare.csv")
    d.to_csv(out / "splitter_compare_items.csv", index=False)
    pd.set_option("display.width", 250)
    fmt = T.copy()
    for c in ["label_share_v1", "cut_on_label_v1", "cut_on_label_v2", "share_k_moved", "median_abs_dk_frac_moved"]:
        fmt[c] = fmt[c].map(lambda v: f"{v:.1%}")
    print(fmt.to_string())
    print(f"moved overall: {int(moved.sum())} of {len(d)}; wrote {out / 'splitter_compare.csv'}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m analysis.splitter_compare results/<run>")
    sys.exit(main(sys.argv[1]))
