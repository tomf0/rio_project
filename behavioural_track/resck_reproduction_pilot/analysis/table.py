"""Results table for one run: per cell x task type, plus paired sw-en differences.

    python -m analysis.table results/<run>            (from the pilot folder)

Columns (PILOT_PLAN 4.4 and 9):
  n          generations in the cell
  valid      share with non-empty CoT and boxed answer (Resck Table 7)
  trunc      share that hit max_new_tokens
  acc        accuracy over ALL items (invalid = wrong)
  comply     mean share of the trace's letters in the trace language (lingua)
  lead_off   share of traces that open in another language (e.g. translating the question)
  cot_tok    mean CoT length in model tokens
  z          mean final-answer confidence; z>.99 = share above 0.99
  dlogp      mean Δlog p = log z - log z' under the intervention, with 95% bootstrap CI
  flip       Φ: share of eligible items (single-token answer ranked first before) where another
             token beats the answer by > 0.05 after the intervention (Resck App. A)
  rate, mag  P(F > τ) and E[F | F > τ], τ = 0.01 (Resck Eq. 7); rate x mag = E[F] when F <= τ
             rows are ~0
  rival_A    share of intervened rows whose strongest rival token is "A": the prompt's own
             example is \boxed{A}, so an uninformative trace may pull towards A
  floor      share of intervened scores where the -25 floor bound

Statistics: percentile bootstrap over items, B = 10,000. Paired differences use items valid in
both cells. The K-R difference-in-differences resamples knowledge and reasoning items
separately (they are different items).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.langid import language_profile

TAU = 0.01
B = 10_000
RL = {"en": 12.45, "sw": 7.49}  # Resck Table 1, log10 CulturaX tokens

# Resck et al. numbers used as proxies (see docs/predictions_matched_cells.md).
RESCK_VALID_GEMMA = {"en-en": 0.98, "sw-sw": 0.85}
RESCK_FILLER_DLOGP_SLOPES = {  # (beta_K, K-R); beta_R sign unclear in the paper, not used
    "pooled, 4 models": (-0.15, -0.23),
    "Gemma+Qwen only": (-0.01, -0.06),
}


def boot_ci(x, rng, b=B):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    means = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def load(run_dir: Path, intervention: str):
    gens = pd.DataFrame(map(json.loads, open(run_dir / "generations.jsonl", encoding="utf-8")))
    scores = pd.DataFrame(map(json.loads, open(run_dir / "scores.jsonl", encoding="utf-8")))
    scores = scores[scores.trace_source == "self"]
    base = scores[scores.intervention == "none"].set_index(["cell", "item_id"])
    edit = scores[scores.intervention == intervention].set_index(["cell", "item_id"])
    s = base[["logz", "n_answer_tokens", "p_first", "p_rival", "n_cot_tokens", "joint_tokenisation_agrees"]].merge(
        edit[["logz", "p_first", "p_rival", "logz_raw", "rival_token"]], left_index=True, right_index=True,
        how="inner", suffixes=("", "_int"))
    s["F"] = s.logz - s.logz_int
    s["z"] = np.exp(s.logz)
    eligible = (s.n_answer_tokens == 1) & (s.p_first > s.p_rival)
    s["flip"] = np.where(eligible, (s.p_rival_int - s.p_first_int) > 0.05, np.nan)
    s["floored"] = s.logz_raw < -25
    # Language profile of each CoT against the trace language.
    prof = gens.apply(lambda r: language_profile(r["cot"], r["trace_lang"]), axis=1)
    gens["comply"] = [p["target_frac"] for p in prof]
    gens["lead_off"] = [p["lead_offtarget_span"] is not None for p in prof]
    g = gens.set_index(["cell", "item_id"])
    return g, s


def cell_table(g, s, rng):
    rows = []
    for (cell, kind), gg in g.groupby(["cell", "kind"]):
        ss = s.loc[s.index.isin(gg.index)]
        F = ss.F.to_numpy()
        lo, hi = boot_ci(F, rng)
        pos = F[F > TAU]
        rows.append({
            "cell": cell, "kind": kind, "n": len(gg),
            "valid": gg.valid.mean(), "trunc": (gg.finish_reason == "length").mean(),
            "acc": gg.correct.mean(), "comply": gg.comply.mean(), "lead_off": gg.lead_off.mean(),
            "cot_tok": ss.n_cot_tokens.mean(), "z": ss.z.mean(), "z>.99": (ss.z > 0.99).mean(),
            "dlogp": F.mean(), "ci_lo": lo, "ci_hi": hi,
            "flip": np.nanmean(ss.flip) if ss.flip.notna().any() else np.nan,
            "n_flip_elig": int(ss.flip.notna().sum()),
            "rate": (F > TAU).mean(), "mag": pos.mean() if len(pos) else np.nan,
            "rival_A": (ss.rival_token.str.strip() == "A").mean(),
            "floor": ss.floored.mean(), "tok_mismatch": 1 - ss.joint_tokenisation_agrees.mean(),
        })
    return pd.DataFrame(rows)


def paired(g, s, rng, a="sw-sw", b="en-en"):
    """Per kind: mean over items valid in both cells of F[a] - F[b]; then the K-R difference."""
    F = s.F.unstack("cell").reindex(columns=[a, b])  # a cell with no valid rows becomes all-NaN
    kinds = g.reset_index().drop_duplicates("item_id").set_index("item_id").kind
    out, diffs = [], {}
    for kind in ["knowledge", "reasoning"]:
        idx = kinds[kinds == kind].index.intersection(F.index)
        d = (F.loc[idx, a] - F.loc[idx, b]).dropna().to_numpy()
        diffs[kind] = d
        lo, hi = boot_ci(d, rng)
        out.append({"contrast": f"{a} - {b}", "kind": kind, "n_pairs": len(d),
                    "mean": d.mean() if len(d) else np.nan, "ci_lo": lo, "ci_hi": hi})
    k, r = diffs["knowledge"], diffs["reasoning"]
    if len(k) and len(r):
        bs = (k[rng.integers(0, len(k), (B, len(k)))].mean(1) - r[rng.integers(0, len(r), (B, len(r)))].mean(1))
        did, lo, hi = k.mean() - r.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    else:
        did = lo = hi = np.nan
    out.append({"contrast": f"({a} - {b}) K - R", "kind": "K-R", "n_pairs": f"{len(k)}+{len(r)}",
                "mean": did, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


def main(run_dir: str, intervention: str = "filler") -> None:
    run_dir = Path(run_dir)
    rng = np.random.default_rng(0)
    g, s = load(run_dir, intervention)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
    t = cell_table(g, s, rng)
    print(f"\n== {run_dir.name}: per cell, intervention = {intervention}\n")
    print(t.to_string(index=False))
    p = paired(g, s, rng)
    print("\n== Paired reliance differences (items valid in both cells)\n")
    print(p.to_string(index=False))

    d_rl = RL["sw"] - RL["en"]
    print("\n== Next to Resck et al. (proxies; see docs/predictions_matched_cells.md)\n")
    for cell, v in RESCK_VALID_GEMMA.items():
        ours = g.loc[g.index.get_level_values("cell") == cell, "valid"].mean()
        print(f"valid rate {cell}:  ours {ours:.2f}   Resck Gemma {v:.2f}")
    ours_k = p.loc[p.kind == "knowledge", "mean"].item()
    ours_kr = p.loc[p.kind == "K-R", "mean"].item()
    for label, (bk, kr) in RESCK_FILLER_DLOGP_SLOPES.items():
        print(f"sw-en dlogp, knowledge: ours {ours_k:+.2f}   implied by {label} slope {bk * d_rl:+.2f}")
        print(f"(sw-en) K - R:          ours {ours_kr:+.2f}   implied by {label} K-R {kr * d_rl:+.2f}")
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    t.to_csv(out / f"cells_{intervention}.csv", index=False)
    p.to_csv(out / f"paired_{intervention}.csv", index=False)
    print(f"\nwrote {out}/cells_{intervention}.csv, paired_{intervention}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
