"""src/christine_adapter.py (run brief 15 Dec, A6) on a synthetic partner kit built from real items."""

import json

import pytest

from src.christine_adapter import OFFSETS, adapt
from src.data import load_items
from src.prompts import Cell, build_prompt


def _kit(tmp_path, tok, n=3, lang="en"):
    kit = tmp_path / "partner_kit_v3"
    d = kit / "reference" / "gemma-3-4b-it" / lang
    d.mkdir(parents=True)
    items = [it for it in load_items() if it.subtask == "clinical_knowledge"][:n]
    recs, unlearn = [], []
    for i, it in enumerate(items):
        row = int(it.item_id.split("/")[1]) + OFFSETS[it.subtask]  # her global MMLU row
        prompt, _ = build_prompt(tok, it.text, Cell(lang, lang))
        capped = i == 2
        full = "\n\nFirst we recall the rule. So it holds.\n\n\\boxed{%s}" % it.gold
        recs.append({"id": f"{it.subtask}/{row}", "row": row, "subject": it.subtask, "lang": lang,
                     "question": it.text[lang]["question"], "options": it.text[lang]["options"],
                     "correct_letter": it.gold, "cot_prompt": prompt.removeprefix("<bos>"),
                     "cot": "First we recall the rule. So it holds.", "full_text": full,
                     "box_prefix": full[: full.rindex("\\boxed{") + len("\\boxed{")],
                     "nocot_probs": [0.25] * 4, "cot_probs": [0.25] * 4,
                     "truncation": {"n_generated": 20, "hit_eos": not capped, "cut_by_max_tokens": capped,
                                    "valid": not capped}})
        if i == 0:
            unlearn.append(row)
    (d / "cots.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"bos_added": True}))
    split = {"split": {"task": {"clinical_knowledge": {"cot": [], "unlearn": unlearn, "verify": []}}}}
    (kit / "reference" / "split_400.json").write_text(json.dumps(split))
    return kit, recs, items


def test_adapter_rows(tmp_path, tok):
    kit, recs, items = _kit(tmp_path, tok)
    rows, report = adapt(kit, tok, "christine_bf16")
    assert [r["item_id"] for r in rows] == [it.item_id for it in items]
    for r, rec in zip(rows, recs):
        assert r["generated"] == rec["full_text"] and r["prompt"] == "<bos>" + rec["cot_prompt"]
        assert r["dtype"] == "bfloat16" and r["cell"] == "en-en" and r["her_id"] == rec["id"]
        assert r["valid"] and r["letter"] == r["gold"] and r["correct"]
    assert [r["finish_reason"] for r in rows] == ["eos", "eos", "length"]  # the third hit her 1,024 cap
    assert [r["her_valid"] for r in rows] == [True, True, False]
    assert [r["unlearn_target"] for r in rows] == [True, False, False]
    assert report["en"]["valid ours True hers False"] == 1 and report["en"]["capped"] == 1


@pytest.mark.parametrize("field, value, match", [
    ("question", "Something else?", "question, options or gold differ"),
    ("cot_prompt", "<start_of_turn>user\nQ?", "cot_prompt differs"),
    ("box_prefix", "\n\nOther text.\n\n\\boxed{", "box_prefix"),
])
def test_adapter_stops_on_any_mismatch(tmp_path, tok, field, value, match):
    kit, recs, _ = _kit(tmp_path, tok)
    recs[1][field] = value
    path = kit / "reference" / "gemma-3-4b-it" / "en" / "cots.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        adapt(kit, tok, "christine_bf16")
