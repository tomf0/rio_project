"""Perturber-quality subset (CONTROLS.md, artefact table): a second perturbation batch on a fixed
subset of an existing run's traces, in its own run folder.

    python -m src.make_subset results/<source run> <subset run name> [per_subtask=25] [seed=20261208]

Picks `per_subtask` item_ids per subtask with a fixed seed from data/items.jsonl (all 8 subtasks, so
100 per kind), the SAME items in every language, chosen WITHOUT looking at the generations (selecting
on validity would pick easier items in low-valid languages such as yo). Copies those rows of the
source run's generations.jsonl into results/<subset run name>/generations.jsonl; invalid generations
are copied too and simply get no perturbation request, so n per language = valid items among the 200.
Writes subset_items.json (the chosen ids). Never overwrites an existing generations.jsonl.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]


def main(source: str, name: str, *opts: str) -> None:
    o = dict(a.split("=", 1) for a in opts)
    per, seed = int(o.get("per_subtask", 25)), int(o.get("seed", 20261208))
    items = [json.loads(l) for l in open(PILOT_DIR / "data" / "items.jsonl", encoding="utf-8")]
    by_sub: dict[str, list[str]] = {}
    for it in items:
        by_sub.setdefault(it["subtask"], []).append(it["item_id"])
    rng = random.Random(seed)
    chosen = sorted(i for sub in sorted(by_sub) for i in rng.sample(sorted(by_sub[sub]), per))
    out = PILOT_DIR / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "generations.jsonl").exists():
        sys.exit(f"{out}/generations.jsonl exists; not overwriting")
    keep = set(chosen)
    rows = [l for l in open(Path(source) / "generations.jsonl", encoding="utf-8") if json.loads(l)["item_id"] in keep]
    (out / "generations.jsonl").write_text("".join(rows), encoding="utf-8")
    (out / "subset_items.json").write_text(json.dumps({"source": str(source), "per_subtask": per, "seed": seed,
                                                       "item_ids": chosen}, indent=1), encoding="utf-8")
    langs: dict[str, list[int]] = {}
    for l in rows:
        r = json.loads(l)
        langs.setdefault(r["trace_lang"], [0, 0])[0] += 1
        langs[r["trace_lang"]][1] += r["valid"]
    print(f"{len(chosen)} items ({per} per subtask, seed {seed}); generations copied (n, valid) per language: {langs}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python -m src.make_subset results/<source run> <subset run name> [per_subtask=25] [seed=20261208]")
    main(*sys.argv[1:])
