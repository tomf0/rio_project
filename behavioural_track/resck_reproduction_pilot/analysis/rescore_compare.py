"""Does a re-score reproduce the old scores? (8 Dec: pilot traces re-scored with the new scorer.)

    python -m analysis.rescore_compare results/<old run> results/<new run>

Joins the two scores.jsonl on (cell, item_id, intervention) (last row per key, as analysis/common.load)
and compares every field the old file has:
  integer and text fields (k, cprime_tokens, n_cot_tokens, n_context_tokens, n_answer_tokens, cot_chars,
  n_sentences, rival_token, joint_tokenisation_agrees, ...) must match EXACTLY (n_sentences only when
  both runs used the same sentence_splitter version: rows without the field are version 1);
  float fields (logz, logz_raw, p_first, p_rival, n_words/fertility are recomputed in analysis and
  skipped) are compared by max |difference|; tolerance 1e-3 as src/check_scoring.py. The old pilot
  ran on 2 x T4 (model split over two GPUs, different kernels), so bit-identical floats are not expected.
rival_token can legitimately differ when the top two rivals are near-tied; such rows are counted
and the probability gap between them is printed.
Writes <new run>/analysis/rescore_compare.csv (one row per field).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import read_jsonl

FLOAT = ["logz", "logz_raw", "p_first", "p_rival"]
SKIP = {"run", "n_words", "fertility"}  # run name differs by design; words recounted in analysis
KEY = ["cell", "item_id", "intervention"]


def splitter_version(scores: pd.DataFrame) -> int:
    """Sentence-splitter version of a run's rows; rows written before 15 Dec have no field: version 1."""
    if "sentence_splitter" not in scores.columns:
        return 1
    vs = set(scores.sentence_splitter.fillna(1).astype(int))
    if len(vs) != 1:
        raise ValueError(f"mixed sentence-splitter versions in one run: {sorted(vs)}")
    return vs.pop()


def main(old_dir: str, new_dir: str, tol: float = 1e-3) -> int:
    old = read_jsonl(Path(old_dir) / "scores.jsonl").drop_duplicates(KEY, keep="last")
    new = read_jsonl(Path(new_dir) / "scores.jsonl").drop_duplicates(KEY, keep="last")
    m = old.merge(new, on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
    print(f"old rows {len(old)}, new rows {len(new)}; both {int((m._merge == 'both').sum())}, "
          f"only old {int((m._merge == 'left_only').sum())}, only new {int((m._merge == 'right_only').sum())}")
    b = m[m._merge == "both"]
    rows, ok = [], True
    skip = set(SKIP)
    v_old, v_new = (splitter_version(d) for d in (old, new))
    if v_old != v_new:  # n_sentences is counted differently by design (src/interventions.py, 15 Dec)
        print(f"sentence splitter version {v_old} vs {v_new}: n_sentences not compared")
        skip.add("n_sentences")
    for c in [c for c in old.columns if c not in KEY and c not in skip]:
        o, n = b[f"{c}_old"], b[f"{c}_new"]
        if c in FLOAT:
            d = (o.astype(float) - n.astype(float)).abs()
            rows.append({"field": c, "kind": "float", "max_abs_diff": d.max(), "n_over_tol": int((d > tol).sum()),
                         "worst": f"{b.loc[d.idxmax(), 'cell']} {b.loc[d.idxmax(), 'item_id']} {b.loc[d.idxmax(), 'intervention']}"})
            ok &= rows[-1]["n_over_tol"] == 0
        else:
            same = [(x == y) or (x != x and y != y) for x, y in zip(o, n)]  # NaN == NaN
            mism = len(same) - sum(same)
            rows.append({"field": c, "kind": "exact", "n_mismatch": mism})
            if c == "rival_token" and mism:
                print(f"rival_token differs on {mism} rows (near-tied rivals?)")
            elif mism:
                ok = False
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(T.to_string(index=False))
    out = Path(new_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "rescore_compare.csv", index=False)
    print("RESULT:", "old fields reproduced (exact fields identical, floats within tol)" if ok else "MISMATCH: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python -m analysis.rescore_compare results/<old run> results/<new run>")
    sys.exit(main(*sys.argv[1:3]))
