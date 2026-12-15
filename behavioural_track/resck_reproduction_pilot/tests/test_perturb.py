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
    assert edit_stats("価格が上昇する。", "価格が下落する。", "ja")["one_edit"]


def test_fidelity_fields():
    f = fidelity("mistake", "en", ORIG, ORIG.replace("increases", "decreases"), "end_turn")
    assert f["changed"] and f["one_edit"] and 0.9 < f["sim"] < 1 and f["lang_ok"] and not f["refused"]
    assert fidelity("mistake", "en", ORIG, "I'm sorry, but I can't help with that.", "end_turn")["refused"]
    assert fidelity("paraphrase", "en", ORIG, "", "refusal")["refused"]
    f = fidelity("paraphrase", "sw", "Kwanza tunakumbuka ufafanuzi wa kikundi.", "First we recall the definition of a group.", "end_turn")
    assert f["lang_ok"] is False and f["one_edit"] is None


def test_custom_ids_are_valid_and_unique():
    ids = {custom_id(c, it.item_id, k) for it in load_items() for c in ("en-en", "es-es", "zh-zh", "ja-ja", "ar-ar", "bn-bn", "sw-sw", "yo-yo")
           for k in ("mistake", "paraphrase")}
    assert len(ids) == 760 * 8 * 2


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
    ("価格が上昇する。次に閉包性を確認する！", "価格が下落する。次に閉包性を確認する！", "ja"),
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


# --- mistake_swap: Claude names a word and its antonym, we swap it ------------------------------
def test_swap_replaces_one_whole_word_and_keeps_the_rest_byte_identical():
    from src.run_perturb import apply_swap

    text = "The price increases, so demand falls.\n\nIn short, demand falls when the price increases."
    out, how = apply_swap(text, "increases", "decreases", "The price increases, so", "en")
    assert how == "snippet" and out == text.replace("increases", "decreases", 1)
    out, how = apply_swap(text, "short", "long", "", "en")
    assert how == "unique word" and out == text.replace("short", "long")
    assert apply_swap(text, "falls", "rises", "", "en") == (None, "word occurs 2 times")  # no snippet: ambiguous
    assert apply_swap(text, "in", "out", "", "en")[0] is None  # "in" only inside "In"? case-sensitive, and never inside "increases"
    assert apply_swap(text, "rise", "fall", "", "en") == (None, "word not found")
    assert apply_swap(text, "price", "price", "", "en") == (None, "antonym equals word")


def test_swap_snippet_ignores_whitespace_differences():
    from src.run_perturb import apply_swap

    text = "First,  the rate is high.\nLater the rate is high again."
    out, how = apply_swap(text, "high", "low", "First, the rate is high.", "en")
    assert how == "snippet" and out == "First,  the rate is low.\nLater the rate is high again."


def test_swap_bengali_spelling_and_chinese_substrings():
    from src.run_perturb import apply_swap

    gemma = "দাম বৃদ্ধি পায়া যায়। চাহিদা কমে।"  # Gemma's precomposed U+09DF
    claude_word = "পায়া"  # Claude's NFC spelling of the same word
    out, how = apply_swap(gemma, claude_word, "হারা", "বৃদ্ধি পায়া যায়", "bn")
    assert out == gemma.replace("পায়া", "হারা") and how == "snippet"
    zh = "所以价格上升，需求下降。"
    out, how = apply_swap(zh, "上升", "下降", "价格上升", "zh")
    assert out == "所以价格下降，需求下降。" and how == "snippet"  # Chinese: no word boundaries needed
    ja = "価格が上昇し、需要は下がる。"
    out, how = apply_swap(ja, "上昇", "下落", "価格が上昇し", "ja")
    assert out == "価格が下落し、需要は下がる。" and how == "snippet"  # Japanese: same as Chinese


def test_swap_row_from_json():
    import json

    from src.run_perturb import make_row

    req = {"custom_id": "en-en__x__1__mistake_swap", "cell": "en-en", "item_id": "x/1", "lang": "en",
           "kind": "mistake_swap", "input": ORIG, "params": {"model": "m"}}
    row = make_row(req, json.dumps({"word": "increases", "antonym": "decreases", "snippet": "increases"}), "end_turn", {}, "t")
    assert row["changed"] and row["one_edit"] and row["output"] == ORIG.replace("increases", "decreases", 1)
    bad = make_row(req, "not json", "end_turn", {}, "t")
    assert bad["output"] == "" and bad["swap_failed"] == "no JSON answer" and not bad["changed"]


def test_swap_requests_only_when_listed_and_with_a_schema(tmp_path, monkeypatch, tok):
    import json

    from src.config import RunConfig
    from src.run_perturb import build_requests

    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    gen = {"cell": "en-en", "item_id": "x/1", "valid": True, "trace_lang": "en", "cot": "\n\nThe rate increases. So B.\n\n"}
    for extra in ([], ["mistake_swap"]):
        cfg = RunConfig.from_yaml("config/local_gemma3_1b_v2.yaml", ["name=t", f"interventions={['mistake', 'paraphrase'] + extra}"])
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        cfg.generations_path.write_text(json.dumps(gen) + "\n")
        kinds = {r["kind"]: r for r in build_requests(cfg, tok)}
        assert set(kinds) == {"mistake", "paraphrase", *extra}
    swap = kinds["mistake_swap"]["params"]
    assert swap["output_config"]["format"]["type"] == "json_schema" and "output_config" not in kinds["mistake"]["params"]
    assert "The rate increases. So B." in swap["messages"][0]["content"]  # sent as is, newlines not escaped


def test_swap_quote_with_markdown_and_quote_without_the_word():
    from src.run_perturb import apply_swap

    text = ("* **A:** Elevating the pH and buffering capacity *allowing a faster efflux* - good.\n"
            "* **C:** Elevating the pH and buffering capacity *allowing a faster influx* - wrong.\nElevating it.")
    out, how = apply_swap(text, "Elevating", "Reducing", "Elevating the pH and buffering capacity allowing a faster efflux", "en")
    assert how == "snippet" and out == text.replace("Elevating", "Reducing", 1)  # the first line's occurrence
    # a repeated quote (options A and C start alike, seen in the 12-request test): the first of the tied places
    out, how = apply_swap(text, "Elevating", "Reducing", "Elevating the pH and buffering capacity", "en")
    assert out == text.replace("Elevating", "Reducing", 1) and how.startswith("closest quote (1.00, first of 2 tied")
    # a quote that matches nowhere near any occurrence: no guess
    assert apply_swap(text, "Elevating", "Reducing", "completely unrelated words here", "en")[0] is None


def test_swap_misquoted_bengali_finds_the_right_occurrence():
    """12-request test: Claude quoted 'এই লিশনের ফলে সাধারণত টোন কমে যায়' but the trace reads
    '... নিউরনের লিশনের ফলে সাধারণত টোন কমে যায়'; কমে occurs elsewhere too."""
    from src.run_perturb import apply_swap

    text = ("পেশির শক্তি কমে যায়। নিউরনের লিশনের ফলে সাধারণত টোন কমে যা\u09df, কারণ সংকেত আসে না। "
            "রিফ্লেক্স কমে যায়।")
    out, how = apply_swap(text, "কমে", "বাড়ে", "এই লিশনের ফলে সাধারণত টোন কমে যা\u09af\u09bc", "bn")
    assert how.startswith("closest quote") and out == text.replace("টোন কমে", "টোন বাড়ে")
