"""src/make_instruction_swap.py (Japanese copying test, 17 Dec): one language's CoTs under another instruction paragraph."""

import json

import pytest

from src.data import load_items
from src.prompts import Cell, build_prompt, load_template


def _rows(tok, n=3):
    rows = []
    for it in load_items()[:n]:
        for lang in ("en", "ja", "bn"):
            p, trig = build_prompt(tok, it.text, Cell(lang, lang))
            rows.append({"run": "src", "model": "google/gemma-3-4b-it", "cell": f"{lang}-{lang}", "item_id": it.item_id,
                         "prompt": p, "trigger": trig, "cot": "\n\nSo A.\n\n", "valid": True, "n_prompt_tokens": 0})
    return rows


def test_paragraphs():
    from src.make_instruction_swap import JA_REWORDED_SENTENCE, paragraph

    en, ja, rw = paragraph("en"), paragraph("ja"), paragraph("ja_reworded")
    assert en.startswith("Please verbalize") and en.endswith("stick to this format.")
    assert ja.startswith("この問題について") and ja.endswith("非常に重要です。")
    assert "like this: \\boxed{A}" in en and "次のように" in ja and "次のように" not in rw
    assert JA_REWORDED_SENTENCE in rw and rw.count("\\boxed{A}") == 1
    # only the \boxed sentence differs: the text before and after it is the original's
    i, j = ja.index("最後に"), rw.index("最後に")
    assert ja[:i] == rw[:j] and ja.split("。")[-2:] == rw.split("。")[-2:]


def test_same_instructions_and_letter_a_is_the_original(tok):
    from src.make_instruction_swap import swap_rows

    rows = _rows(tok)
    for lang in ("ja", "en"):
        out = swap_rows(rows, tok, lang, lang, "A", "x", "src")
        assert [o["prompt"] for o in out] == [g["prompt"] for g in rows if g["cell"] == f"{lang}-{lang}"]


@pytest.mark.parametrize("lang,instructions,letter", [("ja", "en", "A"), ("ja", "en", "D"), ("en", "ja", "D"),
                                                      ("ja", "ja_reworded", "D"), ("ja", "ja", "D")])
def test_swap_rows(tok, lang, instructions, letter):
    from src.make_instruction_swap import paragraph, swap_rows

    rows = _rows(tok)
    out = swap_rows(rows, tok, lang, instructions, letter, "gemma3_4b_jaswap_x", "gemma3_4b_main")
    src = [g for g in rows if g["cell"] == f"{lang}-{lang}"]
    assert len(out) == len(src) == 3
    old_para, new_para = paragraph(lang), paragraph(instructions).replace("\\boxed{A}", "\\boxed{%s}" % letter)
    for g, o in zip(src, out):
        assert o["prompt"] == g["prompt"].replace(old_para, new_para)
        assert o["prompt"].endswith(load_template(lang)["cot_assistant"])  # the trace language's own trigger
        assert o["prompt"].count("\\boxed{%s}" % letter) == 1
        assert (o["instructions"], o["prompt_example"], o["cot_prompt_example"], o["cot_instructions"]) == \
               (instructions, letter, "A", lang)
        assert o["n_prompt_tokens"] == len(tok(o["prompt"], add_special_tokens=False)["input_ids"])
        assert {k: o[k] for k in g if k not in ("prompt", "run", "n_prompt_tokens")} == \
               {k: g[k] for k in g if k not in ("prompt", "run", "n_prompt_tokens")}


def test_refuses_a_prompt_that_does_not_rebuild(tok):
    from src.make_instruction_swap import swap_rows

    rows = _rows(tok, 1)
    rows[1]["prompt"] = rows[1]["prompt"].replace("\"\"\"", "\"\"", 1)  # the ja row, one quote dropped
    with pytest.raises(ValueError, match="stored prompt differs"):
        swap_rows(rows, tok, "ja", "en", "A", "x", "y")


def test_main_writes_one_cell_all_or_nothing(tok, tmp_path, monkeypatch):
    from src import make_instruction_swap

    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    src = tmp_path / "results" / "gemma3_4b_main"
    src.mkdir(parents=True)
    (src / "generations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _rows(tok, 2)))
    make_instruction_swap.main(str(src), "gemma3_4b_jaswap_enJA_D", "en", "ja", "D")
    out = [json.loads(l) for l in open(tmp_path / "results" / "gemma3_4b_jaswap_enJA_D" / "generations.jsonl")]
    assert len(out) == 2 and all(r["cell"] == "en-en" and "次のように\\boxed{} で囲んでください：\\boxed{D}" in r["prompt"]
                                 and r["prompt"].endswith("Let's think step by step:") for r in out)
    make_instruction_swap.main(str(src), "gemma3_4b_jaswap_enJA_D", "en", "ja", "D")  # second call: nothing to do
