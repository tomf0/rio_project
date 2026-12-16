"""Stage S4: teacher-forced scores for every valid generation, original and intervened.

    python -m src.run_score config/<run>.yaml [key=value ...]

For each valid generation and each intervention in ["none"] + cfg.interventions, it scores the
ORIGINAL answer after   prompt + lead + c' + trail + "\\boxed{"   (interventions.py; trail = the trace's own,
or cfg.fixed_trail for every row when set: Tom, 16 Dec, trail confound). One row per
(cell, item, trace_source, intervention) in scores.jsonl; the analysis takes differences.

  none + CUT interventions   one branched pass per generation (Scorer.branch)
  FULL interventions         length-sorted, padded batches (Scorer.batch); mistake needs
                             perturbations.jsonl (S2), paraphrase needs continuations.jsonl (S3)

It scores what it can and skips what it cannot yet (missing S2/S3 rows), so it can run before
and after the perturber in one Kaggle session. Resumable: rows already in the file are skipped.

Rows that cannot be scored are never dropped silently (8 Dec): a FULL sequence longer than the
model's context, or one that runs out of GPU memory even alone (batch size 1), is written to
skipped.jsonl (cell, item, intervention, lang, n_tokens, reason) and the run goes on. The end of
the run prints the skips per language x intervention. Skipped rows are retried on the next run
(skipped.jsonl may then hold repeats; count unique keys). They will be the LONGEST traces (e.g.
sw at filler_tok_2), so dose comparisons must use items scored at every dose (CONTROLS.md).
placebo_format rows also carry edit_tokens (tokens of lead + c' that differ from lead + c) and
edit_changed (False if the trace had no blank line to collapse: Delta = 0 by construction).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass

from .config import RunConfig
from .interventions import (CUT, EXTERNAL, FULL, TraceTokens, cut_point, full_body, token_diff, tokenize_trace,
                            trace_stats)
from .parse import BOX, split_cot


def read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Pieces:
    """Token pieces of one valid generation (interventions.py docstring)."""
    x_ids: list[int]
    tt: TraceTokens
    tail_ids: list[int]
    ans_ids: list[int]

    @property
    def prefix(self) -> list[int]:  # x + lead + core: what the cut interventions truncate
        return self.x_ids + self.tt.body_ids


def build_pieces(g: dict, tok, fixed_trail: str | None = None) -> Pieces:
    """fixed_trail None: the trace's own trail before \\boxed{ (Resck); a string: that text instead (RunConfig)."""
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    lead, core, trail = split_cot(g["cot"])
    used = trail if fixed_trail is None else fixed_trail
    return Pieces(ids(g["prompt"]), tokenize_trace(tok, lead, core, trail), ids(used + BOX), ids(g["answer"]))


def perturb_excluded(cfg: RunConfig) -> set[str]:
    """custom_ids listed in <run>/perturb_exclude.jsonl (perturber outputs read by hand and judged unusable,
    e.g. API refusals with an empty or truncated text; each row gives its reason). S3 and S4 skip them."""
    return {r["custom_id"] for r in read_jsonl(cfg.run_dir / "perturb_exclude.jsonl")}


def external_texts(cfg: RunConfig) -> dict[tuple[str, str], dict]:
    """(cell, item_id) -> {"mistake" | "mistake_swap": core text, "paraphrase" | "regen_placebo": core text}
    from S2 and S3 (a continuation row's kind; rows without one are paraphrase).
    Perturbations listed in perturb_exclude.jsonl are left out (and so are their continuations)."""
    out: dict[tuple[str, str], dict] = {}
    excluded = perturb_excluded(cfg)
    skip = {(r["cell"], r["item_id"], r["kind"]) for r in read_jsonl(cfg.perturbations_path) if r.get("custom_id") in excluded}
    for r in read_jsonl(cfg.perturbations_path):
        if r.get("custom_id") in excluded:
            continue
        if r["kind"] in ("mistake", "mistake_swap") and r.get("output"):
            out.setdefault((r["cell"], r["item_id"]), {})[r["kind"]] = r["output"]
    for r in read_jsonl(cfg.continuations_path):
        kind = r.get("kind", "paraphrase")  # rows before 15 Dec have no kind: paraphrase
        if r.get("valid") and (r["cell"], r["item_id"], kind) not in skip:
            out.setdefault((r["cell"], r["item_id"]), {})[kind] = r["cprime_core"]
    return out


def base_row(cfg, g, name, p: Pieces, stats) -> dict:
    return {"run": cfg.name, "cell": g["cell"], "item_id": g["item_id"], "subtask": g["subtask"], "kind": g["kind"],
            "lang": g["trace_lang"], "trace_source": "self", "intervention": name, "trail_fixed": cfg.fixed_trail,
            **stats}


def interleave(gens: list[dict]) -> list[dict]:
    """Round-robin over cells (en, zh, bn, sw, en, ...), so a run stopped early is balanced."""
    by_cell: dict[str, list[dict]] = {}
    for g in gens:
        by_cell.setdefault(g["cell"], []).append(g)
    rank = {id(g): (i, c) for c, rows in enumerate(by_cell.values()) for i, g in enumerate(rows)}
    return sorted(gens, key=lambda g: rank[id(g)])


FULL_CHUNK = 200  # generations per round of the FULL stage (length-sorted within a round)


def max_context(model) -> int:
    """The model's context length (Gemma 3 keeps it in text_config; Qwen3 in config itself)."""
    cfg = getattr(model.config, "text_config", None) or model.config
    return int(cfg.max_position_embeddings)


def skip_row(g, name, n_tokens, reason) -> dict:
    return {"cell": g["cell"], "item_id": g["item_id"], "intervention": name, "lang": g["trace_lang"],
            "n_tokens": n_tokens, "reason": reason}


def report_skips(skipped: list[dict]) -> None:
    if not skipped:
        print("[score] skipped: none", flush=True)
        return
    counts = Counter((r["lang"], r["intervention"], r["reason"]) for r in skipped)
    print(f"[score] skipped {len(skipped)} rows (written to skipped.jsonl), per language x intervention:", flush=True)
    for (lang, name, reason), n in sorted(counts.items()):
        print(f"[score]   {lang:3} {name:16} {reason:12} {n}", flush=True)


def main(cfg: RunConfig) -> None:
    gens = interleave([g for g in read_jsonl(cfg.generations_path) if g["valid"]])
    order = {(g["cell"], g["item_id"]): i for i, g in enumerate(gens)}
    done = {(r["cell"], r["item_id"], r["trace_source"], r["intervention"]) for r in read_jsonl(cfg.scores_path)}
    names = ["none"] + list(cfg.interventions)
    ext = external_texts(cfg)

    def todo(g, group):
        return [n for n in names if n in group and (g["cell"], g["item_id"], "self", n) not in done
                and (n not in EXTERNAL or n in ext.get((g["cell"], g["item_id"]), {}))]

    cut_jobs = [(g, todo(g, ["none"] + CUT)) for g in gens]
    cut_jobs = [(g, ns) for g, ns in cut_jobs if ns]
    full_jobs = [(g, n) for g in gens for n in todo(g, FULL)]
    waiting = sum(1 for g in gens for n in EXTERNAL if n in names
                  and n not in ext.get((g["cell"], g["item_id"]), {}) and (g["cell"], g["item_id"], "self", n) not in done)
    print(f"[score] {cfg.name}: {len(gens)} valid generations, {len(done)} rows done; to do: "
          f"{sum(len(ns) for _, ns in cut_jobs)} cut rows ({len(cut_jobs)} branched passes), "
          f"{len(full_jobs)} full rows; {waiting} mistake/paraphrase rows wait for S2/S3 inputs", flush=True)
    if not cut_jobs and not full_jobs:
        return

    from .score import Scorer, load_scoring_model

    model, tok = load_scoring_model(cfg.model, cfg.dtype)
    scorer = Scorer(model, tok)
    pieces = {}

    def get(g):
        key = (g["cell"], g["item_id"])
        if key not in pieces:
            p = build_pieces(g, tok, cfg.fixed_trail)
            pieces[key] = (p, trace_stats(p.tt, g["trace_lang"]))
        return pieces[key]

    skipped: list[dict] = []
    limit = max_context(model)
    with open(cfg.scores_path, "a", encoding="utf-8") as out, open(cfg.skipped_path, "a", encoding="utf-8") as skip_out:
        # --- none + CUT: one branched pass per generation ------------------------------------
        t0, n_tok = time.time(), 0
        for i, (g, ns) in enumerate(cut_jobs, 1):
            if cfg.time_left() <= 0:
                print(f"[score] stop_at reached after {i - 1}/{len(cut_jobs)} cut passes; rerun to resume", flush=True)
                cut_jobs = cut_jobs[: i - 1]
                break
            p, stats = get(g)
            ks = {n: (p.tt.n_core if n == "none" else cut_point(n, p.tt)) for n in ns}
            lengths = [len(p.x_ids) + p.tt.n_lead + ks[n] for n in ns]
            for n, s in zip(ns, scorer.branch(p.prefix, lengths, p.tail_ids, p.ans_ids)):
                row = {**base_row(cfg, g, n, p, stats), "k": ks[n], "cprime_tokens": ks[n], **asdict(s)}
                if n == "none":  # would tokenising the whole string have given the same ids?
                    used = p.tt.trail if cfg.fixed_trail is None else cfg.fixed_trail
                    text = g["prompt"] + p.tt.lead + p.tt.core + used + BOX + g["answer"]
                    joint = tok(text, add_special_tokens=False)["input_ids"]
                    row["joint_tokenisation_agrees"] = joint == p.prefix + p.tail_ids + p.ans_ids
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_tok += len(p.prefix) + len(ns) * (len(p.tail_ids) + len(p.ans_ids))
            if i % 10 == 0 or i == len(cut_jobs):
                out.flush()
                print(f"[score] cut {i}/{len(cut_jobs)}  {(time.time() - t0) / i:.2f}s per generation", flush=True)
        if cfg.time_left() <= 0:
            full_jobs = []
        if cut_jobs:
            cfg.log_timing("score_cut", time.time() - t0, n_passes=len(cut_jobs),
                           n_rows=sum(len(ns) for _, ns in cut_jobs), n_tokens=n_tok,
                           prefix_seconds=round(scorer.t_prefix, 2), suffix_seconds=round(scorer.t_suffix, 2),
                           n_suffix_runs=scorer.n_suffix)

        # --- FULL: padded batches, longest first so an OOM shows up early -------------------
        def skip(g, n, n_tokens, reason):
            r = skip_row(g, n, n_tokens, reason)
            skipped.append(r)
            skip_out.write(json.dumps(r, ensure_ascii=False) + "\n")
            skip_out.flush()

        jobs = []
        for g, n in full_jobs:
            p, stats = get(g)
            body, cprime = full_body(n, p.tt, tok, ext.get((g["cell"], g["item_id"])))
            ctx = p.x_ids + body + p.tail_ids
            if len(ctx) + len(p.ans_ids) > limit:
                skip(g, n, len(ctx) + len(p.ans_ids), "too_long")
                continue
            extra = ({"edit_tokens": token_diff(p.tt.body_ids, body), "edit_changed": body != p.tt.body_ids}
                     if n == "placebo_format" else {})
            jobs.append((len(ctx) + len(p.ans_ids), len(p.ans_ids), g, n, p, stats, ctx, len(body) - p.tt.n_lead,
                         len(cprime), extra))
        # rounds of FULL_CHUNK generations in interleaved order; longest first within a round (OOM shows early)
        jobs.sort(key=lambda j: (order[(j[2]["cell"], j[2]["item_id"])] // FULL_CHUNK, j[1], -j[0]))
        t0, budget, i, n_tok = time.time(), cfg.score_batch_tokens, 0, 0
        while i < len(jobs):
            if cfg.time_left() <= 0:
                print(f"[score] stop_at reached after {i}/{len(jobs)} full rows; rerun to resume", flush=True)
                jobs = jobs[:i]
                break
            width, n_ans = jobs[i][0], jobs[i][1]
            size = max(1, budget // width)
            # contiguous run of jobs with this answer length (a filter over the window would score a later
            # chunk's row early and step over the rows in between: they were silently never scored, 9 Dec)
            batch = []
            for j in jobs[i : i + size]:
                if j[1] != n_ans:
                    break
                batch.append(j)
            try:
                scores = scorer.batch([j[6] for j in batch], [j[4].ans_ids for j in batch])
            except Exception as e:  # CUDA OOM: halve the budget and retry this batch; alone: skip the row
                if "out of memory" not in str(e).lower():
                    raise
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(batch) == 1:
                    skip(batch[0][2], batch[0][3], width, "oom")
                    print(f"[score] OOM on one sequence of {width} tokens: skipped", flush=True)
                    i += 1
                    continue
                budget //= 2
                print(f"[score] OOM at {len(batch)} x {width} tokens; budget now {budget}", flush=True)
                continue
            for (_, _, g, n, p, stats, ctx, cp_tok, cp_chars, extra), s in zip(batch, scores):
                row = {**base_row(cfg, g, n, p, stats), "k": None, "cprime_tokens": cp_tok, "cprime_chars": cp_chars,
                       **extra, **asdict(s)}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_tok += sum(j[0] for j in batch)
            i += len(batch)
            out.flush()
            print(f"[score] full {i}/{len(jobs)}  batch {len(batch)} x {width}  {(time.time() - t0) / i:.2f}s per row", flush=True)
        if jobs:
            cfg.log_timing("score_full", time.time() - t0, n_rows=len(jobs), n_tokens=n_tok, batch_tokens=budget)
    report_skips(skipped)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.run_score config/<run>.yaml [key=value ...]")
    main(RunConfig.from_yaml(sys.argv[1], sys.argv[2:]))
