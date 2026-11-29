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


# --- Same edit statistics as Resck's notebook (our own implementation) -----------------------
from tests.resck_ref import needs_resck, notebook_functions  # noqa: E402

PAIRS = [
    (ORIG, ORIG.replace("increases", "decreases"), "en"),
    (ORIG, ORIG.replace("increases", "does not increase"), "en"),
    (ORIG, ORIG.replace("increases", "decreases").replace("heart", "lung"), "en"),
    ("**Step 1:** the rate _is_ high, (very) high!", "**Step 1:** the rate _is_ low, (very) low!", "en"),
    ("Kwanza, tunakumbuka: kiwango ni “juu”.", "Kwanza, tunakumbuka: kiwango ni “chini”.", "sw"),
    ("প্রথমে আমরা সংজ্ঞা মনে করি। উত্তর হল B।", "প্রথমে আমরা সংজ্ঞা ভুলে যাই। উত্তর হল B।", "bn"),
    ("所以答案是增加。然后检查封闭性！", "所以答案是减少。然后检查封闭性！", "zh"),
    ("a b\tc\n\n d", "a b c d", "en"),
    ("", "x", "en"),
]


@needs_resck
@pytest.mark.parametrize("a, b, lang", PAIRS)
def test_edit_stats_same_as_resck(a, b, lang):
    theirs = notebook_functions("_norm", "_words", "edit_stats")["edit_stats"](a, b, lang)
    ours = edit_stats(a, b, lang)
    assert ours["one_edit"] == bool(theirs["one_edit"]) and ours["sim"] == pytest.approx(theirs["sim_norm"])


def test_match_spelling_bengali_ya():
    """Claude returned Bengali য় as U+09AF U+09BC where Gemma wrote U+09DF; Gemma tokenises the two
    differently, so the output must be respelled like the input before scoring."""
    from src.run_perturb import match_spelling

    gemma = "প্রক্রিয়া এবং উপাদান"
    claude = gemma.replace("য়", "য়")
    assert claude != gemma and match_spelling(claude, gemma) == gemma
    assert match_spelling(gemma, claude) == claude  # the other direction too
    assert not fidelity("mistake", "bn", gemma, claude, "end_turn")["changed"]
    assert match_spelling("所以答案是减少。", "所以答案是增加。") == "所以答案是减少。"  # no-op without such characters
    mixed = "নিয\u09bcে প্রক্রি\u09dfা"  # Gemma uses both spellings in one trace
    claude = "নিয\u09bcে প্রক্রি\u09af\u09bcা নয়"  # NFC throughout, plus an added word
    assert match_spelling(claude, mixed) == mixed + " নয়"
