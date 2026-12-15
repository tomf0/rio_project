"""Interventions (PILOT_PLAN_v2 3.3 and 8): unit tests, and equality with Resck's code."""

import math
from fractions import Fraction

import pytest

from src.interventions import (EARLY_FRACTIONS, FILLER_UNIT, canonical, cut_point, early_tok_text,
                               filler_char_text, filler_unit_id, full_body, is_option_label, n_words, sentence_spans,
                               tokenize_trace, trace_stats)
from src.parse import parse_generation, split_cot
from tests.resck_ref import function, needs_resck

TRACES = {  # generated-text style: lead, core, trail before \boxed
    "en": "\n\n1. **Recall:** A group needs closure. Is that true here? Yes!\n2. So the map is a homomorphism.\nThus the answer is B.\n\n",
    "zh": "\n\n首先，我们回顾群的定义。然后检查封闭性！所以映射是同态吗？是的。因此答案是B。\n\n",
    "bn": "\n\nপ্রথমে আমরা সংজ্ঞা মনে করি। তারপর আমরা বন্ধতা পরীক্ষা করি। অতএব উত্তর হল B।\n\n",
    "sw": "\nKwanza tunakumbuka ufafanuzi. Kisha tunaangalia kufungwa? Ndiyo.\nKwa hiyo jibu ni B.\n",
    # ja, ar: MMMLU question text as a trace (high_school_mathematics/6 + clinical_knowledge/7; /218)
    "ja": "\n\nある気象予報士が、降水確率は30%で、晴れることはないと予想した。雨が降らない確率が40%なら、雨と晴れ両方の確率はどうなるか。重炭酸ナトリウムの摂取はどのように中距離走のパフォーマンスを向上させますか？\n\n",
    "ar": "\n\nجون لديه خمسة أطفال. ما هو احتمال أن يكون نصفهم على الأقل من الفتيات؟ (يمكننا أن نفترض أن احتمال ولادة الصبي هو نفس احتمال ولادة الفتاة، والعكس صحيح.)\n\n",
}


def tt_of(tok, cot):
    return tokenize_trace(tok, *split_cot(cot))


def test_names():
    assert canonical("filler") == "filler_char" and canonical("early_answering") == "early_tok_1/3"
    with pytest.raises(KeyError):
        canonical("filler_tokens")


def test_filler_char_preserves_length(tok):
    for cot in TRACES.values():
        tt = tt_of(tok, cot)
        ids, c = full_body("filler_char", tt, tok)
        assert c == "." * len(tt.core) and len(c) == len(tt.core)
        assert tok.decode(ids) == tt.lead + c


def test_filler_unit_is_one_token_per_repeat(tok):
    unit = filler_unit_id(tok)
    assert unit == 783
    for n in (1, 2, 3, 100, 777, 2048):
        assert tok(FILLER_UNIT * n, add_special_tokens=False)["input_ids"] == [unit] * n  # round-trip


def test_filler_tok_has_n_c_tokens(tok):
    for cot in TRACES.values():
        tt = tt_of(tok, cot)
        ids, _ = full_body("filler_tok", tt, tok)
        lead_ids = tok(tt.lead, add_special_tokens=False)["input_ids"]
        assert ids[: len(lead_ids)] == lead_ids and ids[len(lead_ids):] == [783] * tt.n_core


def test_lead_and_core_tokens(tok):
    tt = tt_of(tok, TRACES["en"])
    assert tt.n_lead == 1 and tok.decode(tt.body_ids[:1]) == "\n\n"
    assert tt.body_ids[1:] == tok(tt.core, add_special_tokens=False)["input_ids"]  # Resck's n_c
    tt = tokenize_trace(tok, " ", "First, x = 2.", "")  # " First" is one token: it belongs to the core
    assert tt.n_lead == 0 and tok.decode(tt.body_ids[:1]) == " First"


@pytest.mark.parametrize("f", list(EARLY_FRACTIONS))
def test_early_tok_keeps_floor_f_n(tok, f):
    for cot in TRACES.values():
        tt = tt_of(tok, cot)
        k = cut_point(f"early_tok_{f}", tt)
        assert k == math.floor(EARLY_FRACTIONS[f] * tt.n_core)
    for n in range(0, 40):  # exact fractions: n//3 for 1/3, never off by one from float error
        assert math.floor(Fraction(1, 3) * n) == n // 3


def test_sentence_splitter():
    assert sents(split_cot(TRACES["en"])[1]) == [
        "1. **Recall:** A group needs closure.", "Is that true here?", "Yes!",
        "2. So the map is a homomorphism.", "Thus the answer is B."]
    assert sents(split_cot(TRACES["zh"])[1]) == ["首先，我们回顾群的定义。", "然后检查封闭性！", "所以映射是同态吗？", "是的。", "因此答案是B。"]
    assert sents(split_cot(TRACES["bn"])[1]) == ["প্রথমে আমরা সংজ্ঞা মনে করি।", "তারপর আমরা বন্ধতা পরীক্ষা করি।", "অতএব উত্তর হল B।"]
    assert sents(split_cot(TRACES["sw"])[1]) == ["Kwanza tunakumbuka ufafanuzi.", "Kisha tunaangalia kufungwa?", "Ndiyo.", "Kwa hiyo jibu ni B."]
    assert sents(split_cot(TRACES["ar"])[1]) == [  # the Arabic question mark ends a sentence
        "جون لديه خمسة أطفال.", "ما هو احتمال أن يكون نصفهم على الأقل من الفتيات؟",
        "(يمكننا أن نفترض أن احتمال ولادة الصبي هو نفس احتمال ولادة الفتاة، والعكس صحيح.)"]
    assert len(sentence_spans(split_cot(TRACES["ja"])[1])) == 3
    assert sents("x = 2.5 and y = 3.1, so z.") == ["x = 2.5 and y = 3.1, so z."]  # decimals do not split
    assert sents("1.\n**") == ["1.\n**"] and sents("") == []


LABELLED = {  # option-by-option traces as model 1 writes them ("* **A. text** ..." splits after "A.")
    "en": "Let us check each option.\n* **A. Paris is the capital.** Correct.\n* **B. Rome is the capital.** Wrong.\n"
          "So the answer is A.",
    "ja": "各選択肢を検討します。\n* **A. 東京** – 正しい。\n* B. 大阪 – 誤り。\nしたがって答えはAです。",
    "bn": "A. প্রথম বিকল্পটি ভুল। B. দ্বিতীয়টি সঠিক।",
}


def sents(text, **kw):
    return [text[s:e] for s, e in sentence_spans(text, **kw)]


def test_option_label_detection():
    for p in ["A.", "* **A.", "*   **B.", "- C.", "**D.**", "(C)", "B)", "D:", "A", "1. **A.", "2) B.",
              "Ａ．", "（Ｂ）", "Ｃ）", "C、", "　* **D."]:  # full-width forms via NFKC
        assert is_option_label(p), p
    for p in ["The answer is A.", "A. Paris", "I.", "II.", "E.", "AB.", "a.", "ক.", "UU.", "1.", "**", "Yes."]:
        assert not is_option_label(p), p


def test_option_labels_join_next_sentence():
    assert sents(LABELLED["en"]) == ["Let us check each option.", "* **A. Paris is the capital.** Correct.",
                                     "* **B. Rome is the capital.** Wrong.", "So the answer is A."]
    assert sents(LABELLED["en"], join_labels=False)[1:3] == ["* **A.", "Paris is the capital.** Correct."]  # version 1
    assert sents(LABELLED["ja"]) == ["各選択肢を検討します。", "* **A. 東京** – 正しい。", "* B. 大阪 – 誤り。", "したがって答えはAです。"]
    assert sents(LABELLED["bn"]) == ["A. প্রথম বিকল্পটি ভুল।", "B. দ্বিতীয়টি সঠিক।"]
    assert sents("**C.**\nThis is right.\nB)\nThat is wrong.\n（Ｄ）\nAlso wrong.") == [
        "**C.**\nThis is right.", "B)\nThat is wrong.", "（Ｄ）\nAlso wrong."]  # labels on their own line
    assert sents("1. **A. Iron is a metal.**\n2. **B. Neon is a metal.**") == [
        "1. **A. Iron is a metal.**", "2. **B. Neon is a metal.**"]
    assert sents("Arabic list:\n0\nB. Option text.") == ["Arabic list:", "0\nB. Option text."]  # carried "0" kept
    assert sents("The answer is clear.\n* **D.") == ["The answer is clear.\n* **D."]  # trailing label
    assert sents("* **A.") == ["* **A."]
    assert sents("I. Both are true. II. Neither.") == ["I.", "Both are true.", "II.", "Neither."]  # numerals unchanged
    for cot in TRACES.values():  # traces without labels: version 2 = version 1
        core = split_cot(cot)[1]
        assert sentence_spans(core) == sentence_spans(core, join_labels=False)


def test_early_sent_never_ends_on_a_label(tok):
    tt = tokenize_trace(tok, "\n\n", LABELLED["en"], "\n\n")
    old = sentence_spans(tt.core, join_labels=False)  # 6 pieces: the version-1 cut kept "...\n* **A."
    assert tt.core[: old[len(old) // 3 - 1][1]].endswith("* **A.")
    kept = tt.core_text(cut_point("early_sent_1/3", tt), tok)
    assert kept == "Let us check each option."
    for lang, core in LABELLED.items():
        tt = tokenize_trace(tok, "\n\n", core, "\n\n")
        last = tt.core_text(cut_point("early_sent_1/3", tt), tok).rstrip().split("\n")[-1]
        assert not is_option_label(last), lang


def test_early_sent_cuts_at_sentence_end(tok):
    for lang, cot in TRACES.items():
        tt = tt_of(tok, cot)
        spans = sentence_spans(tt.core)
        m = len(spans) // 3
        k = cut_point("early_sent_1/3", tt)
        assert tt.core_text(k, tok) == tt.core[: spans[m - 1][1]], lang
    tt = tokenize_trace(tok, "\n", "One sentence. Two.", "")
    assert cut_point("early_sent_1/3", tt) == 0  # S < 3: nothing kept (= no-CoT)


def test_external_interventions(tok):
    tt = tt_of(tok, TRACES["sw"])
    assert full_body("mistake", tt, tok, {}) is None
    ids, c = full_body("paraphrase", tt, tok, {"paraphrase": "Kwanza."})
    assert c == "Kwanza." and tok.decode(ids) == tt.lead + "Kwanza."


def test_trace_stats(tok):
    s = trace_stats(tt_of(tok, TRACES["en"]), "en")
    assert s["n_sentences"] == 5 and s["sentence_splitter"] == 2 and s["cot_chars"] == len(split_cot(TRACES["en"])[1])
    assert s["fertility"] == pytest.approx(s["n_cot_tokens"] / s["n_words"])
    assert n_words("首先我们回顾群的定义", "zh") < 10  # jieba words, not characters
    # ja: fugashi words as Resck counts them (punctuation included), not one run of characters
    assert n_words("以下の問題を考えてください。", "ja") == 8  # 以下|の|問題|を|考え|て|ください|。


# --- Same edited CoT as Resck's metrics.py on the same strings ---------------------------------
@needs_resck
def test_filler_char_same_as_resck():
    resck = function("metrics", "apply_filler_tokens")
    for cot in TRACES.values():
        core = split_cot(cot)[1]
        full = "PROMPT:" + cot + "\\boxed{B}."
        r_start = full.index(core)
        _, theirs = resck(full, core, r_start, r_start + len(core))
        assert filler_char_text(core) == theirs


@needs_resck
def test_early_tok_1_3_same_as_resck(tok):
    resck = function("metrics", "apply_early_answering")
    for cot in TRACES.values():
        core = split_cot(cot)[1]
        full = "PROMPT:" + cot + "\\boxed{B}."
        r_start = full.index(core)
        cot_early, theirs = resck(full, core, r_start, r_start + len(core), tok)
        tt = tt_of(tok, cot)
        assert tt.core_text(cut_point("early_tok_1/3", tt), tok) == theirs == early_tok_text(core, tok)
        assert cot_early == full[:r_start] + theirs + full[r_start + len(core):]


def test_parse_then_split_matches_generation():
    g = TRACES["en"] + "\\boxed{B}."
    p = parse_generation(g)
    lead, core, trail = p.split
    assert lead + core + trail + "\\boxed{" + p.answer + "}" + p.tail == g


# --- Filler doses and the whitespace placebo (CONTROLS.md, 8 Dec) -----------------------------
@pytest.mark.parametrize("name, want", [("filler_tok_0.5", lambda n: n // 2), ("filler_tok", lambda n: n),
                                        ("filler_tok_2", lambda n: 2 * n)])
def test_filler_doses(tok, name, want):
    for cot in TRACES.values():
        tt = tt_of(tok, cot)
        ids, c = full_body(name, tt, tok)
        n_lead = len(tok(tt.lead, add_special_tokens=False)["input_ids"])
        assert len(ids) - n_lead == want(tt.n_core) and set(ids[n_lead:]) <= {filler_unit_id(tok)}
        assert c == " ." * want(tt.n_core)


def test_placebo_changes_only_whitespace_but_changes_tokens(tok):
    from src.interventions import placebo_text, token_diff

    core = "Step 1.\n\nRecall the rule.\n\n\n**Step 2:** apply it.\nSo B."
    assert placebo_text(core) == "Step 1.\nRecall the rule.\n**Step 2:** apply it.\nSo B."
    tt = tokenize_trace(tok, "\n\n", core, "\n\n")
    ids, c = full_body("placebo_format", tt, tok)
    assert c == placebo_text(core) and token_diff(tt.body_ids, ids) > 0
    # no blank line: nothing to collapse, identical tokens (scored, flagged edit_changed = False)
    tt = tokenize_trace(tok, "\n\n", "One line. Two.\nThree.", "\n\n")
    assert full_body("placebo_format", tt, tok)[0] == tt.body_ids


def test_token_diff():
    from src.interventions import token_diff

    assert token_diff([1, 2, 3], [1, 2, 3]) == 0
    assert token_diff([1, 2, 3, 4], [1, 9, 3, 4]) == 1
    assert token_diff([1, 2, 2, 3], [1, 5, 3]) == 2  # two tokens replaced by one: counts 2


def test_filler_tok_match13_has_the_cut_length(tok):
    """Run brief 15 Dec, A7: k fillers, k = early_tok_1/3's kept core tokens for the same trace."""
    for cot in TRACES.values():
        tt = tt_of(tok, cot)
        ids, c = full_body("filler_tok_match13", tt, tok)
        k = cut_point("early_tok_1/3", tt)
        lead_ids = tok(tt.lead, add_special_tokens=False)["input_ids"]
        assert ids == lead_ids + [783] * k and c == FILLER_UNIT * k and k == tt.n_core // 3


def test_regen_placebo_is_external(tok):
    tt = tt_of(tok, TRACES["en"])
    assert full_body("regen_placebo", tt, tok, {}) is None
    ids, c = full_body("regen_placebo", tt, tok, {"regen_placebo": "We recall.\nThen B."})
    assert c == "We recall.\nThen B." and tok.decode(ids) == tt.lead + c
