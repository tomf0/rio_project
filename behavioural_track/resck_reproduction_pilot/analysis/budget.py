"""Budget calculator (PILOT_PLAN_v2 6): project the full single-session run from the smoke run.

    python -m analysis.budget results/<smoke run> [items=760] [session_h=11] [overhead_h=0.75]

Reads the smoke run's timings.jsonl (one row per stage call, src/config.py log_timing),
generations.jsonl and scores.jsonl, and scales each GPU stage by its natural unit:
  generate, continue   seconds per generated token (vLLM; the smoke batch is small, so vLLM's
                       throughput at full scale will be HIGHER: this projection is conservative)
  score_cut            seconds per token of the branched prefix (one pass per generation)
  score_full           seconds per padded token (batched FULL interventions)
Full-run counts come from `items` per language x the smoke valid rate and mean lengths per
language. overhead_h covers installs, model loads (4 processes) and the equivalence check; the
API batch (S2) runs during S4 part 1 and costs no GPU time unless it is slower than that stage.

Then the options, with their saving, against the session target (12 h Kaggle limit minus a
margin). Under KV branching the extra Early points cost almost nothing, so PILOT_PLAN_v2's first
cut (drop early_tok_0.25 / 0.75) is shown with its real (small) saving.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import read_jsonl


def rates(t: pd.DataFrame) -> dict:
    """Seconds per unit for each stage, summed over all calls of that stage."""
    out = {}
    for stage, unit in [("generate", "n_gen_tokens"), ("continue", "n_gen_tokens"),
                        ("score_cut", "n_tokens"), ("score_full", "n_tokens")]:
        g = t[t.stage == stage]
        if len(g) and g[unit].sum() > 0:
            out[stage] = g.seconds.sum() / g[unit].sum()
    return out


def per_lang(gens: pd.DataFrame, scores: pd.DataFrame, cont: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, g in gens.groupby("trace_lang"):
        s = scores[(scores.lang == lang)] if len(scores) else scores
        none = s[s.intervention == "none"] if len(s) else s
        full = s[s.k.isna()] if len(s) else s
        c = cont[cont.lang == lang] if len(cont) else cont
        rows.append({
            "lang": lang, "n_smoke": len(g), "valid": g.valid.mean(), "gen_tokens": g.n_tokens.mean(),
            "prefix_tokens": (none.n_context_tokens - 0).mean() if len(none) else np.nan,  # prompt + lead + core + tail
            "full_tokens": (full.n_context_tokens + full.n_answer_tokens).mean() if len(full) else np.nan,
            "full_rows_per_gen": len(full) / max(len(none), 1) if len(none) else np.nan,
            "cont_tokens": c.n_tokens.mean() if len(c) else np.nan,
            "cont_valid": c.valid.mean() if len(c) else np.nan,
        })
    L = pd.DataFrame(rows).set_index("lang")
    cols = ["prefix_tokens", "full_tokens", "full_rows_per_gen"]
    missing = L.index[L[cols].isna().any(axis=1)].tolist()
    if missing:  # no valid smoke rows in a language: borrow the other languages' means (warned)
        print(f"WARNING: no scored smoke rows for {missing}; using other languages' means for them")
        L[cols] = L[cols].fillna(L[cols].mean())
    return L


def project(r: dict, L: pd.DataFrame, items: int, cut_share: float = 1.0, full_share: float = 1.0,
            langs: list[str] | None = None) -> dict:
    """Hours per stage. cut_share / full_share scale the cut / full rows (dropping interventions)."""
    L = L.loc[langs] if langs else L
    n_gen = items * len(L)
    n_valid = items * L.valid
    h = {
        "S1 generate": n_gen and r.get("generate", np.nan) * (items * L.gen_tokens).sum() / 3600,
        "S4 cut (branched)": r.get("score_cut", np.nan) * (n_valid * L.prefix_tokens).sum() * cut_share / 3600,
        "S4 full (batched)": r.get("score_full", np.nan) * (n_valid * L.full_rows_per_gen * L.full_tokens).sum() * full_share / 3600,
        "S3 continue": r.get("continue", r.get("generate", np.nan)) * (n_valid * L.cont_tokens.fillna(L.gen_tokens * 0.4)).sum() / 3600,
    }
    return h


def main(run_dir: str, *opts: str) -> None:
    o = dict(a.split("=", 1) for a in opts)
    items, session_h, overhead_h = int(o.get("items", 760)), float(o.get("session_h", 11)), float(o.get("overhead_h", 0.75))
    d = Path(run_dir)
    t, gens = read_jsonl(d / "timings.jsonl"), read_jsonl(d / "generations.jsonl")
    scores, cont = read_jsonl(d / "scores.jsonl"), read_jsonl(d / "continuations.jsonl")
    if not len(t) or not len(gens):
        sys.exit(f"need timings.jsonl and generations.jsonl in {d}")
    r = rates(t)
    L = per_lang(gens, scores, cont)
    pd.set_option("display.width", 200, "display.precision", 3)
    print("== Smoke measurements\n")
    print("seconds per unit:", {k: f"{v:.2e}" for k, v in r.items()})
    if "peak_gb" in t:
        print("peak GPU memory (GB per device) by stage:", t.dropna(subset=["peak_gb"]).groupby("stage").peak_gb.last().to_dict())
    print(L.to_string(), "\n")

    def show(label, h):
        total = sum(v for v in h.values() if v == v) + overhead_h
        flag = "fits" if total <= session_h else "OVER"
        print(f"{label:46} " + "  ".join(f"{k} {v:5.2f}" for k, v in h.items()) + f"  + overhead {overhead_h:.2f}  = {total:5.2f} h  [{flag}]")
        return total

    print(f"== Projection: {items} items per language, session target {session_h} h (Kaggle limit 12 h)\n")
    base = show("full design", project(r, L, items))
    # options, cheapest first in PILOT_PLAN_v2's order, then the ones that actually save time
    c = t[t.stage == "score_cut"]
    if "suffix_seconds" in c and c.suffix_seconds.notna().any() and c.seconds.sum() > 0:
        # dropping 2 of the cut points removes 2 suffix runs per generation, nothing else
        per_run = c.suffix_seconds.sum() / c.n_suffix_runs.sum()
        share = 1 - 2 * per_run * c.n_passes.sum() / c.seconds.sum()
        print(f"(branched pass: {c.prefix_seconds.sum() / c.seconds.sum():.0%} prefix, one suffix run {per_run:.3f} s)")
        show("drop early_tok_0.25, 0.75", project(r, L, items, cut_share=share))
    full_rows = L.full_rows_per_gen.mean()
    if full_rows and full_rows == full_rows:
        show("drop filler_tok", project(r, L, items, full_share=(full_rows - 1) / full_rows))
    for cap in (75, 60, 50):
        frac = min(1.0, cap * 8 / items)
        show(f"cap {cap} items per subtask", project(r, L, int(items * frac)))
    langs = [l for l in L.index if l != "bn"]
    if len(langs) < len(L):
        show("drop bn", project(r, L, items, langs=langs))
    print("\nNotes: generation and continuation rates come from a small vLLM batch, so their projections are"
          " upper bounds. The Early points share one branched pass: dropping two of them saves only their"
          " two short suffix runs per generation (measured above).")
    if base > session_h:
        print(f"\nThe full design is projected OVER the {session_h} h target: choose an option above.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m analysis.budget results/<smoke run> [items=760] [session_h=11] [overhead_h=0.75]")
    main(*sys.argv[1:])
