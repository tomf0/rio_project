from src.interventions import filler_char_text
from src.parse import parse_generation, to_letter


def test_basic():
    p = parse_generation(" The capital is Paris.\n\\boxed{B}.")
    assert p.cot == " The capital is Paris.\n"
    assert p.answer == "B" and p.tail == "." and p.valid and p.letter == "B"


def test_last_box_wins():
    p = parse_generation("Maybe \\boxed{A}? No, it is \\boxed{C}")
    assert p.cot == "Maybe \\boxed{A}? No, it is " and p.answer == "C"


def test_nested_braces():
    p = parse_generation("so \\boxed{\\text{D}}")
    assert p.answer == "\\text{D}" and p.letter == "D"


def test_invalid():
    assert not parse_generation("no box here").valid
    assert not parse_generation("\\boxed{A}").valid  # empty CoT
    assert not parse_generation("reasoning \\boxed{}").valid  # empty answer
    assert not parse_generation("reasoning \\boxed{A").valid  # unclosed (truncated)


def test_letters():
    for s, want in [("A", "A"), (" B ", "B"), ("C.", "C"), ("(D)", "D"), ("A: Idols", "A"),
                    ("\\text{B}", "B"), ("AB", None), ("Answer", None), ("E", None)]:
        assert to_letter(s) == want, s


def test_full_width_letters():
    """NFKC before matching: full-width forms (zh/ja keyboards) are letters; the answer is unchanged."""
    for s, want in [("Ａ", "A"), ("Ｄ", "D"), ("（Ｂ）", "B"), ("Ｃ．", "C"), ("Ａ. 选项", "A"), ("ＡＢ", None), ("Ｅ", None)]:
        assert to_letter(s) == want, s
    p = parse_generation("所以答案是Ａ。\\boxed{Ａ}")
    assert p.valid and p.letter == "A" and p.answer == "Ａ"


def test_filler_preserves_length():
    c = "Step 1: x = 2.\n\nSo y — 3"
    assert filler_char_text(c) == "." * len(c)


# --- Resck's boundaries and a comparison with his parser (PILOT_PLAN_v2 5.5) -----------------
import glob
import json
from collections import Counter

import pytest
import yaml

from src.parse import split_cot
from tests.resck_ref import function, needs_resck

TRIGGER = "Let's think step by step:"


def test_split_cot():
    assert split_cot("\n\nStep 1. So A.\n\n") == ("\n\n", "Step 1. So A.", "\n\n")
    assert split_cot("Thus it is (") == ("", "Thus it is", " (")
    assert not parse_generation("\n\n(\n\\boxed{A}").valid  # core empty: invalid, as in Resck


def _resck(generated):
    """Resck's (core, answer) for our generated text, run on prompt + generation as he does."""
    reasoning, ans, *_ = function("utils", "extract_cot_info")("<prompt> " + TRIGGER + generated)
    return reasoning, ans


def _ours(generated):
    p = parse_generation(generated)
    return p.split[1], p.answer


@needs_resck
@pytest.mark.parametrize("g", [
    "\n\nThe capital is Paris.\n\n\\boxed{B}.",
    " First, x = 2. So (\\boxed{C})",
    "\nMaybe \\boxed{A}? No:\n\n\\boxed{D}<end_of_turn>",
    "\n\n**Answer:** \\boxed{A}",
])
def test_same_as_resck_parser(g):
    assert _ours(g) == _resck(g)


@needs_resck
@pytest.mark.parametrize("g, ours_ans, resck_ans", [
    ("\nso \\boxed{\\text{D}}", "\\text{D}", "\\text{D"),  # nested braces: his regex stops early
    ("\nso \\boxed{ A. }", " A. ", "A"),  # he strips whitespace and a trailing full stop
])
def test_known_disagreements_with_resck_parser(g, ours_ans, resck_ans):
    (oc, oa), (rc, ra) = _ours(g), _resck(g)
    assert oc == rc and oa == ours_ans and ra == resck_ans


TRIGGERS = [yaml.safe_load(open(f, encoding="utf-8"))["cot_assistant"] for f in sorted(glob.glob("prompts/*.yaml"))]


def _known_difference(generated: str, ours_ans: str, resck_ans: str) -> str | None:
    """The two documented differences (test_known_disagreements_with_resck_parser and run brief 15 Dec):
    nested braces in the box (his regex stops at the first "}"), and a generation that writes the trigger
    again (his parser starts after the LAST trigger, ours after the prefill; Qwen3-0.6B smoke rows)."""
    if "{" in ours_ans and ours_ans.startswith(resck_ans):
        return "nested braces"
    if any(t in generated for t in TRIGGERS):
        return "trigger repeated"
    return None


@needs_resck
def test_resck_parser_on_recorded_generations(capsys):
    """On every generations.jsonl under results/: cores must agree; answers may differ only by
    Resck's stripping, apart from the two known differences above (counted and printed; run with -s)."""
    rows = [json.loads(l) for f in glob.glob("results/*/generations.jsonl") for l in open(f, encoding="utf-8")]
    if not rows:
        pytest.skip("no recorded generations")
    bad, known = [], Counter()
    for r in rows:
        (oc, oa), (rc, ra) = _ours(r["generated"]), _resck(r["generated"])
        if parse_generation(r["generated"]).valid and (oc != rc or oa.strip().rstrip(".。 \n") != ra):
            why = _known_difference(r["generated"], oa, ra)
            if why:
                known[why] += 1
            else:
                bad.append((r["cell"], r["item_id"], oa, ra))
    print(f"parser comparison: {len(rows)} generations, known differences {dict(known)}, "
          f"{len(bad)} other disagreements: {bad[:5]}")
    assert not bad
