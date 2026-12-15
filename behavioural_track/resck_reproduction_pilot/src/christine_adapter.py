"""Christine's shared Gemma-3-4B traces -> our generations.jsonl (run brief 15 Dec, A6).

    python -m src.christine_adapter <unzipped partner_kit_v3 folder> christine_bf16

Source: partner_kit_v3/reference/gemma-3-4b-it/<lang>/cots.jsonl, 400 CoTs per language for en es zh ja ar bn yo
(her code: bf16, sdpa, greedy, max 1,024 new tokens, repetition-loop stopping, fixed-shape batches). Her README:
"Compute your metrics in bfloat16, on full_text / cot exactly as stored." So `generated` = her full_text, unchanged.

Checks (any failure stops the script before anything is written):
  1. id: ours = <subject>/<row - offset>, offsets per subject below (her id uses the global MMLU row); the
     question and the four options must equal data/items.jsonl in that language, and the gold letter too.
  2. prompt: "<bos>" + her cot_prompt must equal the prompt our pipeline builds (src/prompts.py) for that item and
     language; then the token ids are identical too (her code strips the template's BOS text and adds one BOS id).
  3. scoring text: for every trace valid by our rule, her box_prefix must equal our lead + core + trail + "\\boxed{"
     (parse_generation(full_text).cot + "\\boxed{"), i.e. we score exactly her text up to the answer.
Validity: `valid` is ours (Resck's rule, src/parse.py); hers is kept as her_valid and the agreement is reported.
finish_reason = "length" if her truncation.cut_by_max_tokens (her cap is 1,024), else "eos"; a capped trace that
still parses as valid is excluded from metrics by analysis/common.load like any other capped-but-valid trace.
Writes results/<run>/generations.jsonl (all or nothing) and results/<run>/adapter_report.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from . import config
from .data import load_items
from .parse import BOX, parse_generation
from .prompts import Cell, build_prompt

MODEL = "google/gemma-3-4b-it"
# ours = row - offset (global MMLU test row -> position within the subject), from the run brief; verified by text
OFFSETS = {"abstract_algebra": 0, "clinical_knowledge": 487, "college_mathematics": 1096, "formal_logic": 2443,
           "global_facts": 2569, "high_school_mathematics": 4228, "professional_medicine": 12165, "world_religions": 13871}


def adapt(kit: Path, tok, run: str) -> tuple[list[dict], dict]:
    items = {it.item_id: it for it in load_items()}
    split = json.load(open(kit / "reference" / "split_400.json", encoding="utf-8"))["split"]["task"]
    unlearn = {(s, r) for s, v in split.items() for r in v["unlearn"]}
    ref = kit / "reference" / "gemma-3-4b-it"
    rows, counts = [], Counter()
    for lang_dir in sorted(p for p in ref.iterdir() if p.is_dir()):
        lang = lang_dir.name
        meta = json.load(open(lang_dir / "meta.json", encoding="utf-8"))
        if not meta.get("bos_added"):
            raise ValueError(f"{lang}: her prompts were encoded without BOS (meta.json bos_added)")
        for line in open(lang_dir / "cots.jsonl", encoding="utf-8"):
            r = json.loads(line)
            item_id = f"{r['subject']}/{r['row'] - OFFSETS[r['subject']]}"
            it = items.get(item_id)
            t = it.text.get(lang) if it else None
            if t is None or t["question"] != r["question"] or t["options"] != r["options"] or it.gold != r["correct_letter"]:
                raise ValueError(f"{lang} {r['id']} -> {item_id}: question, options or gold differ from data/items.jsonl")
            cell = Cell(lang, lang)
            prompt, trigger = build_prompt(tok, it.text, cell)
            if prompt != "<bos>" + r["cot_prompt"]:
                raise ValueError(f"{lang} {r['id']}: her cot_prompt differs from ours")
            p = parse_generation(r["full_text"])
            if p.valid and p.cot + BOX != r["box_prefix"]:
                raise ValueError(f"{lang} {r['id']}: our scoring text differs from her box_prefix")
            tr = r["truncation"]
            rows.append({
                "run": run, "model": MODEL, "dtype": "bfloat16", "cell": cell.name, "prompt_lang": lang, "trace_lang": lang,
                "item_id": item_id, "subtask": it.subtask, "kind": it.kind, "gold": it.gold,
                "prompt": prompt, "trigger": trigger, "n_prompt_tokens": len(tok(prompt, add_special_tokens=False)["input_ids"]),
                "generated": r["full_text"], "n_tokens": tr["n_generated"],
                "finish_reason": "length" if tr["cut_by_max_tokens"] else "eos", "retok_agrees": None,
                "cot": p.cot, "answer": p.answer, "tail": p.tail, "valid": p.valid, "letter": p.letter,
                "correct": p.letter == it.gold if p.letter else False,
                "source": "christine_partner_kit_v3", "her_id": r["id"], "her_row": r["row"], "her_valid": tr["valid"],
                "her_truncation": tr, "unlearn_target": (r["subject"], r["row"]) in unlearn,
                "nocot_probs": r["nocot_probs"], "cot_probs": r["cot_probs"]})
            counts[(lang, "n")] += 1
            counts[(lang, f"valid ours {p.valid} hers {tr['valid']}")] += 1
            counts[(lang, "capped")] += tr["cut_by_max_tokens"]
            counts[(lang, "unlearn_target")] += (r["subject"], r["row"]) in unlearn
    report = {}
    for (lang, k), v in sorted(counts.items()):
        report.setdefault(lang, {})[k] = v
    return rows, report


def main(kit_dir: str, run: str) -> None:
    from transformers import AutoTokenizer

    dest = config.PILOT_DIR / "results" / run / "generations.jsonl"
    if dest.exists():
        print(f"[christine] {dest} exists: nothing to do")
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows, report = adapt(Path(kit_dir), tok, run)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)
    (dest.parent / "adapter_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[christine] wrote {len(rows)} rows to {dest}; all checks passed")
    for lang, c in report.items():
        print(f"  {lang}: {c}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m src.christine_adapter <partner_kit_v3 folder> <run name>")
    main(*sys.argv[1:])
