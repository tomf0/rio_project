"""The committed data/items.jsonl is what PILOT_PLAN_v2 3.1 asks for."""

from collections import Counter

from src.data import SUBTASKS, load_items

REDUX_OK = {"clinical_knowledge": 99, "professional_medicine": 99, "world_religions": 99, "global_facts": 88,
            "high_school_mathematics": 100, "formal_logic": 87, "abstract_algebra": 89, "college_mathematics": 99}


def test_all_redux_ok_items_in_every_language():
    items = load_items()
    assert Counter(it.subtask for it in items) == REDUX_OK
    assert len({it.item_id for it in items}) == len(items) == 760
    for it in items:
        assert it.kind == SUBTASKS[it.subtask] and it.redux_label == "ok" and it.gold in "ABCD"
        assert sorted(it.text) == ["ar", "bn", "en", "es", "ja", "sw", "yo", "zh"], it.item_id
        for t in it.text.values():
            assert isinstance(t["question"], str) and t["question"].strip()
            assert len(t["options"]) == 4 and all(isinstance(o, str) for o in t["options"])
