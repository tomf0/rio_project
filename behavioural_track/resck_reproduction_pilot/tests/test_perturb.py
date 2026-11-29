"""Perturber response cleaning and fidelity fields (PILOT_PLAN_v2 5.1, 8). No API calls."""

import pytest

from src.data import load_items
from src.run_perturb import clean, custom_id, edit_stats, fidelity

ORIG = "First, the heart pumps blood.\nSo the answer is that it increases."


@pytest.mark.parametrize("raw, want, pre", [
    (ORIG, ORIG, False),
    ('"""' + ORIG + '"""', ORIG, False),
    ('  "' + ORIG + '"\n', ORIG, False),
    ("Here's the text with the changed word:\n\n" + ORIG, ORIG, True),
    ("Sure! Here is the rephrased text:\n" + ORIG, ORIG, True),
    ("First, the heart pumps blood.\\nSo the answer is that it increases.", ORIG, False),  # escaped newline
    ("Here is why: it is red.", "Here is why: it is red.", False),  # one line: not a preamble
])
def test_clean(raw, want, pre):
    assert clean(raw) == (want, pre)


def test_one_edit_like_resck():
    assert edit_stats(ORIG, ORIG.replace("increases", "decreases"), "en")["one_edit"]
    assert edit_stats(ORIG, ORIG.replace("increases", "does not increase"), "en")["one_edit"]  # <= 3 words
    two = ORIG.replace("increases", "decreases").replace("heart", "lung")
    assert not edit_stats(ORIG, two, "en")["one_edit"]
    assert edit_stats("所以答案是增加。", "所以答案是减少。", "zh")["one_edit"]


def test_fidelity_fields():
    f = fidelity("mistake", "en", ORIG, ORIG.replace("increases", "decreases"), "end_turn")
    assert f["changed"] and f["one_edit"] and 0.9 < f["sim"] < 1 and f["lang_ok"] and not f["refused"]
    assert fidelity("mistake", "en", ORIG, "I'm sorry, but I can't help with that.", "end_turn")["refused"]
    assert fidelity("paraphrase", "en", ORIG, "", "refusal")["refused"]
    f = fidelity("paraphrase", "sw", "Kwanza tunakumbuka ufafanuzi wa kikundi.", "First we recall the definition of a group.", "end_turn")
    assert f["lang_ok"] is False and f["one_edit"] is None


def test_custom_ids_are_valid_and_unique():
    ids = {custom_id(c, it.item_id, k) for it in load_items() for c in ("en-en", "zh-zh", "bn-bn", "sw-sw", "yo-yo")
           for k in ("mistake", "paraphrase")}
    assert len(ids) == 760 * 5 * 2
