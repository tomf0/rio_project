"""Equivalence check on real weights: fast scoring == a fresh forward pass (PILOT_PLAN_v2 5.3).

    python -m src.check_scoring config/<run>.yaml [n=10] [tol=1e-3]

Takes the first n generations of the run that have a non-empty core (valid ones first; if too
few are valid, truncated ones are used with answer "A": the check is about arithmetic, not
answers, and long truncated traces exercise crops past the sliding window). For each:
  - every cut point (none + all CUT interventions) by Scorer.branch vs Scorer.fresh
  - every FULL intervention that needs no API input (filler_char, the three filler_tok doses,
    placebo_format) by Scorer.batch (chunks of BATCH, heavily padded) vs Scorer.fresh
Prints the largest absolute differences in log z (raw), p_first, p_rival and P(A..D), and exits with
status 1 if any exceeds tol, or if answer_letter or the top-20 token ids (as a set; near-ties may
swap order) differ. Run it in float32 (the default here, whatever the config says).
"""

from __future__ import annotations

import sys
import time

from .config import RunConfig
from .interventions import CUT, EXTERNAL, FULL, cut_point, full_body
from .parse import split_cot
from .run_score import build_pieces, read_jsonl

BATCH = 8  # sequences per padded batch (filler_tok_2 rows reach ~5k tokens)
LOCAL_FULL = [n for n in FULL if n not in EXTERNAL]


def main(cfg: RunConfig, n: int = 10, tol: float = 1e-3) -> int:
    from .score import Scorer, load_scoring_model

    gens = [g for g in read_jsonl(cfg.generations_path) if split_cot(g["cot"])[1]]
    gens = sorted(gens, key=lambda g: not g["valid"])[:n]
    if not gens:
        sys.exit(f"no generations with a CoT in {cfg.generations_path}")
    model, tok = load_scoring_model(cfg.model, cfg.dtype)
    scorer = Scorer(model, tok)
    worst = {"branch": [0.0] * 4, "batch": [0.0] * 4}
    mismatch = {"branch": 0, "batch": 0}

    def diff(kind, a, b):
        d = [abs(a.logz_raw - b.logz_raw), abs(a.p_first - b.p_first), abs(a.p_rival - b.p_rival),
             max(abs(x - y) for x, y in zip(a.letter_probs, b.letter_probs))]
        worst[kind] = [max(x, y) for x, y in zip(worst[kind], d)]
        if a.answer_letter != b.answer_letter or {t[0] for t in a.top20} != {t[0] for t in b.top20}:
            mismatch[kind] += 1

    t_branch = t_fresh = 0.0
    full = []
    for g in gens:
        p = build_pieces({**g, "answer": g["answer"] if g["valid"] else "A"}, tok, cfg.fixed_trail)
        ks = [p.tt.n_core] + [cut_point(c, p.tt) for c in CUT]
        lengths = [len(p.x_ids) + p.tt.n_lead + k for k in ks]
        t0 = time.time()
        branched = scorer.branch(p.prefix, lengths, p.tail_ids, p.ans_ids)
        t1 = time.time()
        for L, s in zip(lengths, branched):
            diff("branch", s, scorer.fresh(p.prefix[:L] + p.tail_ids, p.ans_ids))
        t_branch, t_fresh = t_branch + t1 - t0, t_fresh + time.time() - t1
        print(f"{g['cell']} {g['item_id']:28} prefix {len(p.prefix):5} tok  cuts {ks}  "
              f"branch {t1 - t0:.1f}s vs fresh {time.time() - t1:.1f}s", flush=True)
        for name in LOCAL_FULL:
            body, _ = full_body(name, p.tt, tok)
            full.append((p.x_ids + body + p.tail_ids, p.ans_ids))
    by_len = {}
    for ctx, a in full:
        by_len.setdefault(len(a), []).append((ctx, a))
    for group in by_len.values():
        group.sort(key=lambda x: len(x[0]))
        for i in range(0, len(group), BATCH):
            chunk = group[i : i + BATCH]
            for (ctx, a), s in zip(chunk, scorer.batch([c for c, _ in chunk], [a for _, a in chunk])):
                diff("batch", s, scorer.fresh(ctx, a))
    print(f"\n{len(gens)} generations, dtype {cfg.dtype}, tolerance {tol:g}")
    print(f"time for all cut points: branching {t_branch:.1f}s vs fresh passes {t_fresh:.1f}s")
    ok = True
    for kind, (dz, dp, dr, dl) in worst.items():
        flag = "OK" if max(dz, dp, dr, dl) <= tol and not mismatch[kind] else "FAIL"
        ok &= flag == "OK"
        print(f"{kind:6} vs fresh: max |d log z| {dz:.2e}  |d p_first| {dp:.2e}  |d p_rival| {dr:.2e}  "
              f"|d P(A..D)| {dl:.2e}  letter/top-20 mismatches {mismatch[kind]}  {flag}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.check_scoring config/<run>.yaml [n=10] [tol=1e-3] [key=value ...]")
    opts = {k: v for k, _, v in (a.partition("=") for a in sys.argv[2:]) if k in ("n", "tol")}
    rest = [a for a in sys.argv[2:] if a.partition("=")[0] not in ("n", "tol")]
    cfg = RunConfig.from_yaml(sys.argv[1], ["dtype=float32"] + rest)
    sys.exit(main(cfg, int(opts.get("n", 10)), float(opts.get("tol", 1e-3))))
