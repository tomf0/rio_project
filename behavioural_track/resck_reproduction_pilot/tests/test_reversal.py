"""Option reversal (run brief 15 Dec, A3): option contents reversed, labels kept, gold remapped."""

import json

import pytest

from src.data import LETTERS, OPTION_MAP, load_items, load_refers_to_options, order_items, reverse_options
from src.prompts import Cell, build_messages

REVERSAL_LANGS = ["en", "ja", "bn", "sw"]  # config/runpod_gemma3_4b_reversed.yaml


def test_option_map():
    m = OPTION_MAP["reversed"]
    assert m == {"A": "D", "B": "C", "C": "B", "D": "A"}
    assert all(m[m[L]] == L for L in LETTERS)  # its own inverse
    assert OPTION_MAP["original"] == {L: L for L in LETTERS}
    with pytest.raises(ValueError):
        order_items([], "shuffled")


def test_reversal_moves_content_and_gold_in_every_language():
    items = load_items()
    for it in items:
        r = reverse_options(it)
        assert reverse_options(r) == it  # reversing twice gives the item back
        assert r.item_id == it.item_id and r.gold == OPTION_MAP["reversed"][it.gold]
        for lang, t in it.text.items():
            new = r.text[lang]["options"]
            assert new == t["options"][::-1] and r.text[lang]["question"] == t["question"]
            # the gold CONTENT is unchanged: old gold's text sits under the new gold letter
            assert new[LETTERS.index(r.gold)] == t["options"][LETTERS.index(it.gold)]
    assert items[0].text["en"]["options"] == load_items()[0].text["en"]["options"]  # original not mutated


@pytest.mark.parametrize("lang", REVERSAL_LANGS)
def test_reversed_prompt_differs_only_in_option_lines(lang):
    """For all 760 items: the user message differs from the original only in the four option lines, which
    hold the reversed contents under the same labels; question, instructions and \\boxed{A} unchanged."""
    n = 0
    for it in load_items():
        if lang not in it.text:
            continue
        (orig, trig_o), (rev, trig_r) = (build_messages(x.text, Cell(lang, lang)) for x in (it, reverse_options(it)))
        assert trig_o == trig_r and orig[0] == rev[0]  # trigger and system message
        a, b = orig[1]["content"].split("\n"), rev[1]["content"].split("\n")
        assert len(a) == len(b), it.item_id
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        opts = it.text[lang]["options"]
        start = a.index(f"A. {opts[0]}".split("\n")[0])  # the first option line
        assert all(start <= i < start + 4 for i in diff), it.item_id
        assert b[start:start + 4] == [f"{L}. {o}" for L, o in zip(LETTERS, opts[::-1])], it.item_id
        assert "\\boxed{A}" in rev[1]["content"]
        n += 1
    assert n == 760


def test_refers_to_options_list():
    ids = {it.item_id for it in load_items()}
    refers = load_refers_to_options()
    assert len(refers) == 8 and refers <= ids
    assert {"world_religions/129", "formal_logic/27", "college_mathematics/9"} <= refers


def test_run_generate_writes_reversed_rows(tmp_path, monkeypatch, tok):
    """S1 end to end with a fake model: prompts carry the reversed options; rows carry option_order,
    option_map, the remapped gold, gold_original and refers_to_options."""
    from src import run_generate
    from src.config import RunConfig
    from src.generate import Generation

    class Fake:
        tokenizer = tok

        def generate(self, prompts):
            return [Generation(text="\n\nSo D.\n\n\\boxed{D}", n_tokens=8, finish_reason="eos") for _ in prompts]

    monkeypatch.setattr(run_generate, "make_backend", lambda gcfg: Fake())
    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    cfg = RunConfig.from_yaml("config/runpod_gemma3_4b_reversed.yaml",
                              ["name=t", "cells=[en-en, bn-bn]", "subtasks=[world_religions]", "backend=hf"])
    run_generate.main(cfg)
    rows = [json.loads(l) for l in open(cfg.generations_path, encoding="utf-8")]
    items = {it.item_id: it for it in load_items() if it.subtask == "world_religions"}
    assert len(rows) == 2 * len(items)
    for r in rows:
        it = items[r["item_id"]]
        assert r["option_order"] == "reversed" and r["option_map"] == OPTION_MAP["reversed"]
        assert r["gold_original"] == it.gold and r["gold"] == OPTION_MAP["reversed"][it.gold]
        assert r["correct"] == (r["gold"] == "D")
        assert r["refers_to_options"] == (r["item_id"] in {"world_religions/129", "world_religions/154"})
        lang = r["trace_lang"]
        assert f"A. {it.text[lang]['options'][3]}\n" in r["prompt"] and f"D. {it.text[lang]['options'][0]}\n" in r["prompt"]
