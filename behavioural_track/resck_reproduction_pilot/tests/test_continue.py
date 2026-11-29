from src.run_continue import continuation_row

G = {"cell": "en-en", "item_id": "x/1", "trace_lang": "en", "letter": "B"}


def test_continuation_core_is_prefix_plus_continuation_before_last_box():
    r = continuation_row(G, "We first recall the rule.", " Then we apply it.\n\n\\boxed{B}.", 12, "eos")
    assert r["valid"] and r["cprime_core"] == "We first recall the rule. Then we apply it."
    assert r["cont_letter"] == "B" and r["same_letter"]


def test_no_box_is_invalid():
    r = continuation_row(G, "We first recall the rule.", " Then we keep going and going", 2048, "length")
    assert not r["valid"] and r["invalid_reason"] == "no box" and r["cprime_core"] == ""


def test_box_only_inside_the_paraphrase_does_not_count():
    r = continuation_row(G, "Earlier we wrote \\boxed{A} here.", " Then nothing.", 5, "eos")
    assert not r["valid"]
