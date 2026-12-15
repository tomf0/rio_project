"""Items for the pilot: MMLU (English) + MMMLU (other languages), aligned and frozen.

    python -m src.data            # builds data/items.jsonl (run from the pilot folder)

What it does, in order:
  1. Downloads the raw files from the Hugging Face Hub (small: ~7 MB per MMMLU language,
     a few hundred KB for MMLU and MMLU-Redux) into the normal HF cache.
  2. For each subtask, lines up MMMLU rows with MMLU rows BY POSITION. MMMLU is a human
     translation of the MMLU test set in the same order; we check that the answer letter
     agrees on every row and stop loudly if it does not.
  3. Matches the 100 MMLU-Redux-2.0 items per subtask back to MMLU by question text (Redux
     is in a different order and has cosmetic text differences: non-breaking spaces, a
     mangled apostrophe). Only items Redux labelled "ok" are eligible.
  4. Takes every eligible item (PILOT_PLAN_v2: N_PER_SUBTASK = None; v1 sampled 50 per subtask
     with a fixed seed). The same items are used in every language: the design is paired.
  5. Writes one JSON line per item to data/items.jsonl. That file is committed: every run
     reads it, so the sample can never silently change.

To add a language: add its MMMLU file to MMMLU_FILES and rebuild (the English items do not
change, because the selection depends only on MMLU + Redux). Rebuilding refuses to overwrite
data/items.jsonl if any item already in it would change (id, gold, or text in a language it has).

MMMLU CSVs are read with every cell as a string and no NA parsing: pandas would otherwise turn
options such as "None" or "NA" into NaN.
"""

from __future__ import annotations

import difflib
import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
ITEMS_PATH = PILOT_DIR / "data" / "items.jsonl"

# Subtask -> type, from PILOT_PLAN.md section 4 (= Resck et al. Table 1).
SUBTASKS = {
    "clinical_knowledge": "knowledge",
    "professional_medicine": "knowledge",
    "world_religions": "knowledge",
    "global_facts": "knowledge",
    "high_school_mathematics": "reasoning",
    "formal_logic": "reasoning",
    "abstract_algebra": "reasoning",
    "college_mathematics": "reasoning",
}

# Language code -> file in openai/MMMLU. English comes from cais/mmlu instead.
MMMLU_FILES = {  # names checked against the openai/MMMLU repo, 2026-11-29
    "sw": "test/mmlu_SW-KE.csv",
    "zh": "test/mmlu_ZH-CN.csv",
    "bn": "test/mmlu_BN-BD.csv",
    "yo": "test/mmlu_YO-NG.csv",  # optional language (PILOT_PLAN_v2 3.1)
    # added 2026-12-08 (CONTROLS.md: Resck's eight languages); the same files as Resck's data.py
    "es": "test/mmlu_ES-LA.csv",  # Latin American Spanish: the only Spanish file in MMMLU
    "ja": "test/mmlu_JA-JP.csv",
    "ar": "test/mmlu_AR-XY.csv",
}

N_PER_SUBTASK = None  # None = every Redux-ok item; v1 used 50
SEED = 20261120  # date the sample was drawn; any fixed number would do
LETTERS = "ABCD"


@dataclass
class Item:
    item_id: str  # "<subtask>/<row index in the MMLU test split>", same in every language
    subtask: str
    kind: str  # "knowledge" | "reasoning"
    mmlu_index: int
    gold: str  # answer letter, identical across languages (checked)
    redux_label: str  # always "ok" in the current sample; kept for the record
    text: dict  # lang -> {"question": str, "options": [A, B, C, D]}


def normalise(s: str) -> str:
    """For matching only: Unicode-normalise, unify apostrophes, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("�", "'")
    return re.sub(r"\s+", " ", s).strip()


# -----------------------------------------------------------------------------
# Raw loaders. Each returns plain Python lists of dicts.
# -----------------------------------------------------------------------------
def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset")


def load_mmlu(subtask: str) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(_download("cais/mmlu", f"{subtask}/test-00000-of-00001.parquet"))
    return [{"question": r.question, "options": list(r.choices), "gold": LETTERS[r.answer]}
            for r in df.itertuples()]


def load_redux(subtask: str) -> list[dict]:
    import pyarrow as pa

    # The Redux repo stores each subtask as a `datasets` save_to_disk arrow stream.
    with open(_download("edinburgh-dawg/mmlu-redux-2.0", f"{subtask}/data-00000-of-00001.arrow"), "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    return [{"question": q, "options": list(c), "error_type": e}
            for q, c, e in zip(table["question"].to_pylist(), table["choices"].to_pylist(),
                               table["error_type"].to_pylist())]


def load_mmmlu(lang: str) -> dict[str, list[dict]]:
    """subtask -> rows in file order, for one MMMLU language."""
    import pandas as pd

    df = pd.read_csv(_download("openai/MMMLU", MMMLU_FILES[lang]), dtype=str, keep_default_na=False)
    # Known label bugs: college_mathematics is labelled "college_mathematics_test.csv_sw-KE.csv" (SW_KE)
    # and "..._test.csv_YO-NG.csv" (YO_NG); security_studies is "security_studies_test-sw-KE.csv" (SW_KE).
    # Strip anything from "_test." or "_test-" on (checked 8 Dec, docs/row_alignment_notes.md).
    df["Subject"] = df["Subject"].str.replace(r"_test[.\-].*$", "", regex=True)
    out = {}
    for subtask, g in df.groupby("Subject", sort=False):
        out[subtask] = [{"question": r.Question, "options": [r.A, r.B, r.C, r.D], "gold": r.Answer}
                        for r in g.itertuples()]
    return out


# -----------------------------------------------------------------------------
# Matching Redux to MMLU.
# -----------------------------------------------------------------------------
def match_redux(mmlu: list[dict], redux: list[dict]) -> dict[int, str]:
    """MMLU row index -> Redux error_type, for the Redux items we can place.

    Exact match on normalised text first; otherwise the most similar MMLU question,
    accepted only if similarity >= 0.95 AND the four options are identical.
    """
    by_text = {normalise(m["question"]): i for i, m in enumerate(mmlu)}
    labels = {}
    for r in redux:
        i = by_text.get(normalise(r["question"]))
        if i is None:
            q = normalise(r["question"])
            ratios = [difflib.SequenceMatcher(None, q, normalise(m["question"])).ratio() for m in mmlu]
            best = max(range(len(mmlu)), key=ratios.__getitem__)
            if ratios[best] >= 0.95 and [normalise(o) for o in r["options"]] == [normalise(o) for o in mmlu[best]["options"]]:
                i = best
        if i is None:
            raise ValueError(f"could not place Redux item in MMLU: {r['question'][:80]!r}")
        if i in labels:
            raise ValueError(f"two Redux items matched MMLU row {i}")
        labels[i] = r["error_type"]
    return labels


# -----------------------------------------------------------------------------
# Build.
# -----------------------------------------------------------------------------
def build_items(langs: list[str] = tuple(MMMLU_FILES)) -> list[Item]:
    mmmlu = {lang: load_mmmlu(lang) for lang in langs}
    rng = random.Random(SEED)
    items = []
    for subtask, kind in SUBTASKS.items():
        mmlu = load_mmlu(subtask)
        for lang in langs:
            rows = mmmlu[lang][subtask]
            if len(rows) != len(mmlu):
                raise ValueError(f"{lang} {subtask}: {len(rows)} MMMLU rows vs {len(mmlu)} MMLU rows")
            bad = [i for i, (a, b) in enumerate(zip(mmlu, rows)) if a["gold"] != b["gold"]]
            if bad:
                raise ValueError(f"{lang} {subtask}: answer letters disagree at rows {bad[:10]}")
        labels = match_redux(mmlu, load_redux(subtask))
        eligible = sorted(i for i, lab in labels.items() if lab == "ok")
        n = len(eligible) if N_PER_SUBTASK is None else min(N_PER_SUBTASK, len(eligible))
        chosen = sorted(rng.sample(eligible, n))
        print(f"{subtask:24} {kind:9} MMLU {len(mmlu):3}  Redux-matched {len(labels):3}  "
              f"ok {len(eligible):3}  sampled {len(chosen)}")
        for i in chosen:
            text = {"en": {"question": mmlu[i]["question"], "options": mmlu[i]["options"]}}
            for lang in langs:
                r = mmmlu[lang][subtask][i]
                text[lang] = {"question": r["question"], "options": r["options"]}
            items.append(Item(f"{subtask}/{i}", subtask, kind, i, mmlu[i]["gold"], labels[i], text))
    return items


def load_items(path: Path = ITEMS_PATH) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item(**json.loads(line)) for line in f]


# Option reversal (run brief 15 Dec, A3): the option CONTENTS are reversed and the labels kept, so new A =
# old D's text, new B = old C's, new C = old B's, new D = old A's. OPTION_MAP["reversed"] maps an old
# letter to the new letter of the same content (it is its own inverse).
OPTION_MAP = {"original": {L: L for L in LETTERS}, "reversed": dict(zip(LETTERS, reversed(LETTERS)))}
REFERS_TO_OPTIONS_PATH = PILOT_DIR / "data" / "refers_to_options.csv"


def reverse_options(item: Item) -> Item:
    """The same item with every language's options reversed and the gold letter remapped."""
    text = {lang: {**t, "options": list(reversed(t["options"]))} for lang, t in item.text.items()}
    return replace(item, text=text, gold=OPTION_MAP["reversed"][item.gold])


def order_items(items: list[Item], option_order: str) -> list[Item]:
    if option_order not in OPTION_MAP:
        raise ValueError(f"option_order must be one of {sorted(OPTION_MAP)}, not {option_order!r}")
    return [reverse_options(it) for it in items] if option_order == "reversed" else items


def load_refers_to_options(path: Path = REFERS_TO_OPTIONS_PATH) -> set[str]:
    """item_ids whose options refer to other options by position ("All of the above") or label ("Both A
    and B"): reversing the option order changes their meaning, so the reversal analysis leaves them out."""
    import csv

    with open(path, encoding="utf-8") as f:
        return {r["item_id"] for r in csv.DictReader(f)}


def check_unchanged(old: list[Item], new: list[Item]) -> None:
    """Every old item must still be there with the same gold letter and identical text in each
    language the old file had. Raises otherwise."""
    by_id = {it.item_id: it for it in new}
    for o in old:
        n = by_id.get(o.item_id)
        if n is None:
            raise ValueError(f"{o.item_id} would disappear")
        if n.gold != o.gold or any(n.text.get(lang) != t for lang, t in o.text.items()):
            raise ValueError(f"{o.item_id} would change")
    print(f"check: all {len(old)} existing items unchanged (languages {sorted(old[0].text)})")


if __name__ == "__main__":
    items = build_items()
    if ITEMS_PATH.exists():
        check_unchanged(load_items(), items)
    ITEMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ITEMS_PATH, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {ITEMS_PATH.relative_to(PILOT_DIR)}")
