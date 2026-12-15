"""A copy of a run's generations whose prompt has a different format example (run brief 15 Dec, A4).

    python -m src.make_prompt_variant results/gemma3_4b_main gemma3_4b_exampleB B

Writes results/<new run>/generations.jsonl: every row of the source run (valid or not), unchanged except
  prompt, n_prompt_tokens   the prompt rebuilt with "\\boxed{<letter>}" as the format example
  run                       the new run name
  prompt_example            the new example letter
  cot_prompt_example        "A": the CoT itself was generated under the \\boxed{A} prompt (caveat)
  source_run                the source run's folder name
Scoring (src/run_score.py) then re-scores the source run's CoTs under the new prompt.

Letter A copies the rows with the prompt unchanged (new run name, same checks with zero tokens differing): a
fresh run folder on model 1's CoTs for scoring-only jobs (A5 regen_placebo, A7 filler_tok_match13).

Checks, per row (the script stops at the first failure, before writing anything):
  1. the stored prompt equals the prompt rebuilt from data/items.jsonl and prompts/ with example "A";
  2. the new prompt has the same number of tokens and differs in exactly one token, A -> <letter>.
Rows of the source run are taken as they are (resumable runs can hold a row twice: the last one wins, as
in analysis/common.load).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import config
from .data import load_items, order_items
from .prompts import Cell, build_prompt


def variant_rows(rows: list[dict], tok, letter: str, new_run: str, source_run: str) -> list[dict]:
    items = {it.item_id: it for it in load_items()}
    out = []
    for g in rows:
        it = order_items([items[g["item_id"]]], g.get("option_order", "original"))[0]
        cell = Cell.parse(g["cell"])
        old, _ = build_prompt(tok, it.text, cell)
        if old != g["prompt"]:
            raise ValueError(f"{g['cell']} {g['item_id']}: stored prompt differs from the rebuilt one")
        new, _ = build_prompt(tok, it.text, cell, letter)
        a = tok(old, add_special_tokens=False)["input_ids"]
        b = tok(new, add_special_tokens=False)["input_ids"]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if letter == "A":
            ok = a == b
        else:
            ok = len(a) == len(b) and len(diff) == 1 and tok.decode([a[diff[0]]]) == "A" and tok.decode([b[diff[0]]]) == letter
        if not ok:
            raise ValueError(f"{g['cell']} {g['item_id']}: the new prompt is not the old one with one token A -> {letter}")
        out.append({**g, "run": new_run, "prompt": new, "n_prompt_tokens": len(b), "prompt_example": letter,
                    "cot_prompt_example": "A", "source_run": source_run})
    return out


def main(source_dir: str, new_run: str, letter: str) -> None:
    from transformers import AutoTokenizer

    src = Path(source_dir)
    rows = [json.loads(l) for l in open(src / "generations.jsonl", encoding="utf-8") if l.strip()]
    dest = config.PILOT_DIR / "results" / new_run / "generations.jsonl"
    if dest.exists():
        print(f"[variant] {dest} exists: nothing to do")
        return
    tok = AutoTokenizer.from_pretrained(rows[0]["model"])
    out = variant_rows(rows, tok, letter, new_run, src.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)  # all or nothing: a half-written file never looks finished
    print(f"[variant] wrote {len(out)} rows to {dest} (format example \\boxed{{{letter}}}; all checks passed)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -m src.make_prompt_variant results/<source run> <new run name> <A|B|C|D>  (A = plain copy)")
    main(*sys.argv[1:])
