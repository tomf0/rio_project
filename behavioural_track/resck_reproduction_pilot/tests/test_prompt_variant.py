"""src/make_prompt_variant.py (run brief 15 Dec, A4): model 1's rows re-prompted with \\boxed{B/C/D}."""

import json

import pytest

from src.data import load_items
from src.prompts import Cell, build_prompt


def _rows(tok, n=3):
    rows = []
    for it in load_items()[:n]:
        for lang in ("en", "ja", "bn"):
            p, trig = build_prompt(tok, it.text, Cell(lang, lang))
            rows.append({"run": "src", "model": "google/gemma-3-4b-it", "cell": f"{lang}-{lang}", "item_id": it.item_id,
                         "prompt": p, "trigger": trig, "cot": "\n\nSo A.\n\n", "valid": True, "n_prompt_tokens": 0})
    return rows


@pytest.mark.parametrize("letter", list("ABCD"))
def test_variant_rows(tok, letter):
    from src.make_prompt_variant import variant_rows

    rows = _rows(tok)
    out = variant_rows(rows, tok, letter, "gemma3_4b_example" + letter, "gemma3_4b_main")
    for g, v in zip(rows, out):
        assert v["prompt"] == g["prompt"].replace("\\boxed{A}", "\\boxed{%s}" % letter)
        assert v["prompt_example"] == letter and v["cot_prompt_example"] == "A" and v["source_run"] == "gemma3_4b_main"
        assert v["n_prompt_tokens"] == len(tok(g["prompt"], add_special_tokens=False)["input_ids"])
        assert {k: v[k] for k in g if k not in ("prompt", "run", "n_prompt_tokens")} == \
               {k: g[k] for k in g if k not in ("prompt", "run", "n_prompt_tokens")}


def test_variant_refuses_a_prompt_that_does_not_rebuild(tok):
    from src.make_prompt_variant import variant_rows

    rows = _rows(tok, 1)
    rows[1]["prompt"] = rows[1]["prompt"].replace("\"\"\"", "\"\"", 1)  # one quote dropped
    with pytest.raises(ValueError, match="stored prompt differs"):
        variant_rows(rows, tok, "B", "x", "y")


def test_main_writes_all_or_nothing(tok, tmp_path, monkeypatch):
    from src import make_prompt_variant

    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    src = tmp_path / "results" / "gemma3_4b_main"
    src.mkdir(parents=True)
    (src / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(tok, 2)))
    make_prompt_variant.main(str(src), "gemma3_4b_exampleC", "C")
    out = [json.loads(l) for l in open(tmp_path / "results" / "gemma3_4b_exampleC" / "generations.jsonl")]
    assert len(out) == 6 and all("\\boxed{C}" in r["prompt"] and r["run"] == "gemma3_4b_exampleC" for r in out)
    make_prompt_variant.main(str(src), "gemma3_4b_exampleC", "C")  # second call: nothing to do
