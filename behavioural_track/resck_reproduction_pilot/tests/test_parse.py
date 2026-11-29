from src.interventions import filler_tokens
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


def test_filler_preserves_length():
    c = "Step 1: x = 2.\n\nSo y — 3"
    assert filler_tokens(c) == "." * len(c)
