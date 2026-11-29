"""Stage 2: teacher-forced scores for every valid generation, original and intervened.

    python -m src.run_score config/<run>.yaml [key=value ...]

For each valid generation and each intervention in ["none"] + cfg.interventions, it builds
    prompt + c' + "\\boxed{"        (c' = c for "none")
and scores the ORIGINAL answer a after it. One row per (cell, item, trace_source, intervention)
in scores.jsonl. The analysis computes Delta log p = logz[none] - logz[intervention].

trace_source is "self" (the cell's own generation). Transplants and translated traces will be
further sources: same scoring, a different trace attached to the prompt (PILOT_PLAN 4.3).
Resumable like stage 1.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict

from .config import RunConfig
from .interventions import INTERVENTIONS
from .parse import BOX
from .score import Scorer, load_scoring_model


def main(cfg: RunConfig) -> None:
    with open(cfg.generations_path, encoding="utf-8") as f:
        gens = [r for r in map(json.loads, f) if r["valid"]]
    done = set()
    if cfg.scores_path.exists():
        with open(cfg.scores_path, encoding="utf-8") as f:
            done = {(r["cell"], r["item_id"], r["trace_source"], r["intervention"]) for r in map(json.loads, f)}
    names = ["none"] + list(cfg.interventions)
    todo = [(g, n) for g in gens for n in names if (g["cell"], g["item_id"], "self", n) not in done]
    print(f"[score] {cfg.name}: {len(gens)} valid generations, {len(done)} scores done, {len(todo)} to go", flush=True)
    if not todo:
        return
    model, tok = load_scoring_model(cfg.model, cfg.dtype)
    scorer = Scorer(model, tok)
    t0 = time.time()
    with open(cfg.scores_path, "a", encoding="utf-8") as out:
        for k, (g, name) in enumerate(todo, 1):
            cot = g["cot"] if name == "none" else INTERVENTIONS[name](g["cot"], tok)
            s = scorer.score(g["prompt"] + cot + BOX, g["answer"])
            row = {
                "run": cfg.name, "cell": g["cell"], "item_id": g["item_id"], "subtask": g["subtask"],
                "kind": g["kind"], "trace_source": "self", "intervention": name,
                "cot_chars": len(cot), "n_cot_tokens": len(tok(cot, add_special_tokens=False)["input_ids"]),
                **asdict(s),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 25 == 0 or k == len(todo):
                out.flush()
                print(f"[score] {k}/{len(todo)}  {(time.time() - t0) / k:.2f}s each", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.run_score config/<run>.yaml [key=value ...]")
    main(RunConfig.from_yaml(sys.argv[1], sys.argv[2:]))
