"""Our prompts equal Resck et al.'s, character for character (PILOT_PLAN_v2 3.2, 8)."""

import pytest

from src.data import load_items
from src.prompts import SYSTEM, Cell, build_messages, build_prompt, load_template, perturb_messages
from tests.resck_ref import needs_resck, prompts

LANGS = ["en", "es", "zh", "ja", "ar", "bn", "sw", "yo"]
Q = 'Is 2 > 1?\nA. yes {really}\nB. no\nC. "maybe"\nD. 4\n'  # braces/quotes must pass through


@needs_resck
@pytest.mark.parametrize("lang", LANGS)
def test_templates_match_resck(lang):
    theirs, ours = prompts()["mmmlu"][lang], load_template(lang)
    assert ours["cot_user"].replace("{question}", Q) == theirs["cot_user"].format(question=Q)
    assert ours["cot_assistant"] == theirs["cot_assistant"]
    for k in ["mistake_user", "paraphrase_user"]:
        assert ours[k].replace("{text}", Q) == theirs[k].format(text=Q)


def _resck_question(q):  # their data.py, both the cais/mmlu and the MMMLU branch
    return q["question"] + "\n" + "".join(f"{L}. {c}\n" for L, c in zip("ABCD", q["options"]))


def _resck_messages(q, lang):  # their pipeline.py
    user = prompts()["mmmlu"][lang]["cot_user"].format(question=_resck_question(q))
    return [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user}]


@needs_resck
@pytest.mark.parametrize("lang", LANGS)
def test_messages_match_resck(lang):
    items = [it for it in load_items() if lang in it.text][:25]
    if not items:
        pytest.skip(f"no {lang} items in data/items.jsonl")
    for it in items:
        ours, trigger = build_messages(it.text, Cell(lang, lang))
        assert ours == _resck_messages(it.text[lang], lang), it.item_id
        assert trigger == prompts()["mmmlu"][lang]["cot_assistant"]


@needs_resck
def test_rendered_en_prompt_matches_resck(tok):
    for it in load_items()[:25]:
        ours, _ = build_prompt(tok, it.text, Cell("en", "en"))
        theirs = tok.apply_chat_template(_resck_messages(it.text["en"], "en"), tokenize=False,
                                         add_generation_prompt=True) + prompts()["mmmlu"]["en"]["cot_assistant"]
        assert ours == theirs, it.item_id


def test_rendered_prompt_shape(tok):
    it = load_items()[0]
    p, trigger = build_prompt(tok, it.text, Cell("en", "en"))
    assert p.startswith("<bos><start_of_turn>user\n" + SYSTEM + "\n\n")
    assert p.endswith("<start_of_turn>model\n" + trigger)
    assert '"""\n' + it.text["en"]["question"] + "\nA. " in p
    assert tok(p, add_special_tokens=False)["input_ids"].count(tok.bos_token_id) == 1


@pytest.fixture(scope="module")
def qwen_tok():
    """Model 2's tokenizer (run brief 15 Dec, A2), from the local HF cache only."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-4B-Instruct-2507 tokenizer not cached")


@pytest.mark.parametrize("lang", LANGS)
def test_qwen_prompt_shape(qwen_tok, lang):
    """Qwen has a real system role (the English sentence in its own turn), no BOS token, and the
    2507 Instruct template adds no <think> block; the prompt ends with the prefilled trigger."""
    it = next(it for it in load_items() if lang in it.text)
    p, trigger = build_prompt(qwen_tok, it.text, Cell(lang, lang))
    assert p.startswith("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n")
    assert p.endswith("<|im_end|>\n<|im_start|>assistant\n" + trigger)
    assert "<think>" not in p and "think" not in qwen_tok.chat_template
    assert qwen_tok.bos_token is None
    assert qwen_tok(p)["input_ids"] == qwen_tok(p, add_special_tokens=False)["input_ids"]  # nothing added


def test_qwen_filler_unit(qwen_tok):
    from src.interventions import FILLER_UNIT, filler_unit_id

    unit = filler_unit_id(qwen_tok)
    assert unit == 659
    for n in (1, 2, 3, 777, 2048):
        assert qwen_tok(FILLER_UNIT * n, add_special_tokens=False)["input_ids"] == [unit] * n


def test_perturb_escapes_newlines():
    m = perturb_messages("mistake", "sw", "line one\nline two")
    assert "line one\\nline two" in m[0]["content"] and "\n\"\"\"\nline one" in m[0]["content"]


@pytest.mark.parametrize("lang", LANGS)
def test_format_example_variant_changes_only_the_example(lang):
    """Run brief 15 Dec, A4: example="B" changes \\boxed{A} -> \\boxed{B} once; nothing else differs."""
    a = load_template(lang)["cot_user"]
    for L in "BCD":
        b = load_template(lang, L)["cot_user"]
        assert a.count("\\boxed{A}") == 1 and b.count("\\boxed{A}") == 0 and b.count("\\boxed{%s}" % L) == 1
        assert len(a) == len(b) and [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [a.index("\\boxed{A}") + 7]
    assert load_template(lang, "A") == load_template(lang)
    with pytest.raises(ValueError):
        load_template(lang, "E")
