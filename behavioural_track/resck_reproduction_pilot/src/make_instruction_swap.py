"""Japanese copying test (Tom, 17 Dec; run brief Phase D): one language's CoTs under another instruction paragraph.

    python -m src.make_instruction_swap results/gemma3_4b_main gemma3_4b_jaswap_jaEN_A ja en A

Arguments: source run folder, new run name, trace language (its own matched cell, e.g. ja -> ja-ja), instructions
(en | ja | ja_reworded), format example letter (A-D).
Writes results/<new run>/generations.jsonl: the source run's rows of that cell (valid or not), unchanged except
  prompt, n_prompt_tokens   the prompt rebuilt with the instruction paragraph swapped and \\boxed{<letter>}
  run                       the new run name
  instructions, prompt_example, cot_prompt_example ("A": the CoT was generated under the original prompt),
  cot_instructions (the trace language: the CoT was generated under its own instructions), source_run
The prompt is the trace language's own prompt (src/prompts.py: English system line, header line, question block in
the trace language, trigger) with ONLY the instruction paragraph, the text after the question block's closing
triple quotes, replaced:
  en           prompts/en.yaml's paragraph, verbatim
  ja           prompts/ja.yaml's paragraph, verbatim
  ja_reworded  prompts/ja.yaml's paragraph with its \\boxed sentence reworded to the English structure
               ("... in \\boxed{}, like this: \\boxed{A}."): JA_REWORDED_SENTENCE below; the rest verbatim
Checks, per row (the script stops at the first failure, before writing anything):
  1. the stored prompt equals the prompt rebuilt from data/items.jsonl and prompts/ (original instructions, "A");
  2. the new prompt keeps the original's text before the paragraph (system, header, question) and after it
     (chat template end + trigger) character for character, and contains \\boxed{<letter>} exactly once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import config
from .data import load_items, order_items
from .prompts import FORMAT_EXAMPLE, LETTERS, SYSTEM, Cell, build_prompt, format_question, load_template, render

QUOTES = '"""'
JA_ORIGINAL_SENTENCE = "最後に、正解の選択肢の正確な文字 (A、B、C または D) を次のように\\boxed{} で囲んでください：\\boxed{A}。"
# "Finally, enclose the exact letter of the correct option (A, B, C or D) in \boxed{}. You write it like this: \boxed{A}."
JA_REWORDED_SENTENCE = "最後に、正解の選択肢の正確な文字 (A、B、C または D) を\\boxed{} で囲んでください。このように書きます：\\boxed{A}。"
INSTRUCTIONS = ("en", "ja", "ja_reworded")


def split_user(cot_user: str) -> tuple[str, str]:
    """(everything up to and including the closing triple quotes, the instruction paragraph after the blank line)."""
    head, sep, para = cot_user.rpartition(QUOTES)
    if not sep or not para.startswith("\n\n") or "{question}" not in head:
        raise ValueError("cot_user is not: header, question block in triple quotes, blank line, paragraph")
    return head + sep, para[2:]


def paragraph(instructions: str) -> str:
    if instructions in ("en", "ja"):
        return split_user(load_template(instructions)["cot_user"])[1]
    if instructions == "ja_reworded":
        p = paragraph("ja")
        if p.count(JA_ORIGINAL_SENTENCE) != 1:
            raise ValueError("prompts/ja.yaml no longer contains the original \\boxed sentence")
        return p.replace(JA_ORIGINAL_SENTENCE, JA_REWORDED_SENTENCE)
    raise KeyError(instructions)


def swapped_prompt(tok, text: dict, lang: str, instructions: str, letter: str) -> str:
    """The trace language's prompt with the instruction paragraph swapped and the format example set to letter."""
    if letter not in LETTERS:
        raise ValueError(letter)
    t = load_template(lang)
    head, _ = split_user(t["cot_user"])
    para = paragraph(instructions)
    if para.count(FORMAT_EXAMPLE) != 1:
        raise ValueError(f"{instructions}: the format example {FORMAT_EXAMPLE} must appear exactly once")
    para = para.replace(FORMAT_EXAMPLE, "\\boxed{%s}" % letter)
    q = text[lang]
    user = head.replace("{question}", format_question(q["question"], q["options"])) + "\n\n" + para
    return render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], t["cot_assistant"])


def swap_rows(rows: list[dict], tok, lang: str, instructions: str, letter: str, new_run: str, source_run: str) -> list[dict]:
    items = {it.item_id: it for it in load_items()}
    cell = Cell(lang, lang)
    old_para = paragraph(lang).replace(FORMAT_EXAMPLE, "\\boxed{A}")
    new_para = paragraph(instructions).replace(FORMAT_EXAMPLE, "\\boxed{%s}" % letter)
    out = []
    for g in rows:
        if g["cell"] != cell.name:
            continue
        it = order_items([items[g["item_id"]]], g.get("option_order", "original"))[0]
        old, _ = build_prompt(tok, it.text, cell)
        if old != g["prompt"]:
            raise ValueError(f"{g['cell']} {g['item_id']}: stored prompt differs from the rebuilt one")
        new = swapped_prompt(tok, it.text, lang, instructions, letter)
        i = old.index(old_para)
        pre, post = old[:i], old[i + len(old_para):]
        if old.count(old_para) != 1 or new != pre + new_para + post or new.count("\\boxed{%s}" % letter) != 1:
            raise ValueError(f"{g['cell']} {g['item_id']}: the new prompt is not the old one with only the paragraph swapped")
        out.append({**g, "run": new_run, "prompt": new, "n_prompt_tokens": len(tok(new, add_special_tokens=False)["input_ids"]),
                    "instructions": instructions, "prompt_example": letter, "cot_prompt_example": "A",
                    "cot_instructions": lang, "source_run": source_run})
    if not out:
        raise ValueError(f"no rows of cell {cell.name}")
    return out


def main(source_dir: str, new_run: str, lang: str, instructions: str, letter: str) -> None:
    from transformers import AutoTokenizer

    src = Path(source_dir)
    dest = config.RESULTS_DIR / new_run / "generations.jsonl"
    if dest.exists():
        print(f"[swap] {dest} exists: nothing to do")
        return
    rows = [json.loads(l) for l in open(src / "generations.jsonl", encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(rows[0]["model"])
    out = swap_rows(rows, tok, lang, instructions, letter, new_run, src.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)  # all or nothing
    print(f"[swap] wrote {len(out)} rows to {dest} ({lang} traces, {instructions} instructions, \\boxed{{{letter}}}; checks passed)")


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[3] not in ("ja", "en") or sys.argv[4] not in INSTRUCTIONS:
        sys.exit("usage: python -m src.make_instruction_swap results/<source> <new run> <ja|en> <en|ja|ja_reworded> <A-D>")
    main(*sys.argv[1:])
