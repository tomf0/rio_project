"""Stage 1: generate one chain of thought per (cell, item); append rows to generations.jsonl.

    python -m src.run_generate config/<run>.yaml [key=value ...]

Resumable: rows already in the file are skipped. Each call appends its wall time to
timings.jsonl (for analysis/budget.py). Each row keeps the full prompt and the full
generated text, plus the parse (CoT, answer, validity, letter, correctness), so every later
number can be traced back to text.
Option order (brief 15 Dec, A3): with option_order = "reversed" every item's option contents are reversed
(labels kept) and gold remapped. Every row records option_order, option_map (old letter -> new letter of
the same content), gold_original (gold in the original order) and refers_to_options (data/
refers_to_options.csv: options that name other options, left out of the reversal analysis).
Format example (Phase E, 17 Dec): cfg.prompt_example (default "A") is the letter in "like this: \boxed{X}"; every row
records prompt_example and cot_prompt_example (both X: the CoT is written under that prompt).
"""

from __future__ import annotations

import json
import sys
import time

from .config import RunConfig
from .data import OPTION_MAP, load_items, load_refers_to_options, order_items
from .generate import make_backend
from .parse import parse_generation
from .prompts import Cell, build_prompt


def load_done(path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["cell"], r["item_id"]) for r in map(json.loads, f)}


def main(cfg: RunConfig) -> None:
    out_path = cfg.generations_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    items = order_items(cfg.select_items(load_items()), cfg.option_order)  # reversal: same items, options reversed
    option_map = OPTION_MAP[cfg.option_order]  # old letter -> new letter of the same content
    refers = load_refers_to_options()
    todo = [(Cell.parse(c), it) for c in cfg.cells for it in items if (c, it.item_id) not in done]
    print(f"[gen] {cfg.name}: {len(done)} rows done, {len(todo)} to go", flush=True)
    if not todo:
        return
    backend = make_backend(cfg.gen_config())
    tok = backend.tokenizer
    # vLLM schedules its own batches, so hand it everything at once; hf goes in small batches.
    step = len(todo) if cfg.backend == "vllm" else cfg.batch_size
    t_all, n_gen_tokens = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), step):
            batch = todo[start : start + step]
            prompts = [build_prompt(tok, it.text, cell, cfg.prompt_example) for cell, it in batch]
            t0 = time.time()
            gens = backend.generate([p for p, _ in prompts])
            for (cell, it), (prompt, trigger), g in zip(batch, prompts, gens):
                p = parse_generation(g.text)
                row = {
                    "run": cfg.name, "model": cfg.model, "dtype": cfg.dtype,
                    "cell": cell.name, "prompt_lang": cell.prompt_lang, "trace_lang": cell.trace_lang,
                    "item_id": it.item_id, "subtask": it.subtask, "kind": it.kind, "gold": it.gold,
                    "option_order": cfg.option_order, "option_map": option_map,
                    "gold_original": next(o for o, n in option_map.items() if n == it.gold),
                    "refers_to_options": it.item_id in refers,
                    "prompt": prompt, "trigger": trigger,
                    # the format example's letter; the CoT is generated under it (src/make_prompt_variant.py
                    # copies keep cot_prompt_example "A" and change prompt_example)
                    "prompt_example": cfg.prompt_example, "cot_prompt_example": cfg.prompt_example,
                    "n_prompt_tokens": len(tok(prompt, add_special_tokens=False)["input_ids"]),
                    "generated": g.text, "n_tokens": g.n_tokens, "finish_reason": g.finish_reason,
                    # does re-tokenising the text give the model's own tokens? (scoring re-tokenises)
                    "retok_agrees": tok(g.text, add_special_tokens=False)["input_ids"] == list(g.token_ids),
                    "cot": p.cot, "answer": p.answer, "tail": p.tail, "valid": p.valid,
                    "letter": p.letter, "correct": p.letter == it.gold if p.letter else False,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_gen_tokens += sum(g.n_tokens for g in gens)
            print(f"[gen] {start + len(batch)}/{len(todo)}  {time.time() - t0:.0f}s for {len(batch)}", flush=True)
    cfg.log_timing("generate", time.time() - t_all, n_rows=len(todo), n_gen_tokens=n_gen_tokens,
                   cells=sorted({c.name for c, _ in todo}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.run_generate config/<run>.yaml [key=value ...]")
    main(RunConfig.from_yaml(sys.argv[1], sys.argv[2:]))
