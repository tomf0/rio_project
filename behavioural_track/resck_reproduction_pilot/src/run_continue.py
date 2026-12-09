"""Stage S3: Gemma continues each paraphrased prefix (PILOT_PLAN_v2 5.2; Resck's pipeline.py).

    python -m src.run_continue config/<run>.yaml [key=value ...]

For every valid generation whose paraphrase request succeeded in S2:
    prompt ids = tok(prompt)  +  tok(lead + paraphrased prefix)
(Resck: cot_full[:r_start] + reasoning_paraphrased, i.e. prompt, trigger and the whitespace after
it, then the paraphrase), generated greedily up to max_new_tokens with the same backend as S1.
    c' = core of (paraphrased prefix + continuation), cut before the continuation's last \\boxed{
with Resck's boundaries (parse.split_cot). Scoring later appends the ORIGINAL trail, \\boxed{
and answer, as Resck does (cot_full[r_end:]).

Invalid (not scored) when the continuation has no closed \\boxed{...} (Resck scored these
anyway; the spec drops them and logs the rate) or the perturber output was empty.
One row per (cell, item) in continuations.jsonl, with the full continuation; resumable.
Run as its own process, so vLLM's GPU memory is freed before S4 loads the HF model.
"""

from __future__ import annotations

import json
import sys
import time

from .config import RunConfig
from .generate import make_backend
from .parse import BOX, parse_generation, split_cot
from .run_score import perturb_excluded, read_jsonl


def continuation_row(g: dict, paraphrased: str, cont_text: str, n_tokens: int, finish: str) -> dict:
    p = parse_generation(paraphrased + cont_text)
    has_box = BOX in cont_text and p.answer != ""
    core = split_cot(p.cot)[1] if has_box else ""
    return {"cell": g["cell"], "item_id": g["item_id"], "lang": g["trace_lang"], "paraphrased": paraphrased,
            "continuation": cont_text, "n_tokens": n_tokens, "finish_reason": finish,
            "cprime_core": core, "cont_answer": p.answer if has_box else "", "cont_letter": p.letter if has_box else None,
            "same_letter": (p.letter == g["letter"]) if has_box else None,
            "valid": bool(has_box and core.strip()),
            "invalid_reason": None if has_box and core.strip() else ("no box" if not has_box else "empty core")}


def main(cfg: RunConfig) -> None:
    gens = {(g["cell"], g["item_id"]): g for g in read_jsonl(cfg.generations_path) if g["valid"]}
    done = {(r["cell"], r["item_id"]) for r in read_jsonl(cfg.continuations_path)}
    excluded = perturb_excluded(cfg)
    todo = [(gens[(r["cell"], r["item_id"])], r["output"]) for r in read_jsonl(cfg.perturbations_path)
            if r["kind"] == "paraphrase" and r.get("output", "").strip() and (r["cell"], r["item_id"]) in gens
            and r.get("custom_id") not in excluded
            and (r["cell"], r["item_id"]) not in done]
    print(f"[cont] {cfg.name}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    backend = make_backend(cfg.gen_config())
    tok = backend.tokenizer
    prompts = [tok(g["prompt"], add_special_tokens=False)["input_ids"]
               + tok(split_cot(g["cot"])[0] + para, add_special_tokens=False)["input_ids"] for g, para in todo]
    # vLLM rejects a prompt longer than max_model_len, and that would stop the whole batch: such rows
    # (a runaway paraphrase) are written as invalid instead of generated.
    limit = cfg.max_model_len - 64
    fits = [len(ids) <= limit for ids in prompts]
    too_long = [t for t, ok in zip(todo, fits) if not ok]
    todo = [t for t, ok in zip(todo, fits) if ok]
    prompts = [ids for ids, ok in zip(prompts, fits) if ok]
    step = max(1, len(todo) if cfg.backend == "vllm" else cfg.batch_size)
    t_all, n_valid, n_gen = time.time(), 0, 0
    with open(cfg.continuations_path, "a", encoding="utf-8") as out:
        for g, para in too_long:
            row = {**continuation_row(g, para, "", 0, "not_run"), "invalid_reason": f"prompt over {limit} tokens"}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if too_long:
            print(f"[cont] {len(too_long)} prompts over {limit} tokens written as invalid", flush=True)
        for start in range(0, len(todo), step):
            batch, ids = todo[start : start + step], prompts[start : start + step]
            for (g, para), gen in zip(batch, backend.generate_ids(ids)):
                row = continuation_row(g, para, gen.text, gen.n_tokens, gen.finish_reason)
                n_valid += row["valid"]
                n_gen += gen.n_tokens
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[cont] {start + len(batch)}/{len(todo)}", flush=True)
    print(f"[cont] valid continuations: {n_valid}/{len(todo)}")
    cfg.log_timing("continue", time.time() - t_all, n_rows=len(todo), n_gen_tokens=n_gen, n_valid=n_valid)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.run_continue config/<run>.yaml [key=value ...]")
    main(RunConfig.from_yaml(sys.argv[1], sys.argv[2:]))
