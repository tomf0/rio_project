"""Row-alignment check, MMLU vs MMMLU (CONTROLS.md setup 5; task 4 of 8 Dec).

    python -m analysis.row_alignment          # CPU; first run downloads LaBSE (1.88 GB) to the HF cache

data/items.jsonl assumes MMMLU row i = MMLU row i within each subject; src/data.py only checks that
row counts and answer letters agree. This checks EVERY row of the 8 subjects (1,404 per language), not
only the 760 study items, so a shift starting at some row shows up as a run of consecutive flags. For
each translated row (7 languages):
  digits   numbers in question + options differ from the English row. Every Unicode digit is mapped
           to 0-9 first (Bengali, Arabic-Indic, full-width ...) and separators are ignored, so 0.16 /
           0,16 and 1,000 / 1.000 compare equal. digits_missing = in English only, digits_extra =
           in the translation only.
  latin    zh, ja, ar, bn only: Latin-script tokens in the translation (formulas, acronyms, names left
           untranslated) that are not in the English row (case-insensitive, after NFKC).
  labse    LaBSE embedding of question + options; margin = cosine similarity to its own English row
           minus the best similarity to any OTHER English row of the same subject. margin < 0: the
           nearest English row is not its own (possible misalignment).
The two kinds of problem differ: a MISALIGNED row has a low or negative margin; a TRANSLATION ERROR
in an aligned row (right question, changed number) keeps a high margin, so it is listed separately.

`review` column (what to read by hand, agreed with Tom):
  A_misaligned     margin < 0, any row (read all)
  B_translation    digit mismatch in a study item of a reasoning subject, whatever the margin
                   (a changed number can make the gold answer wrong); read bn and sw in full, and
                   SAMPLE_B random rows (fixed seed) per other language
  C_low_margin     flagged only by digits/latin: the N_C lowest-margin rows per language
Writes docs/row_alignment_flags.csv (every flagged row, review lists first, then by margin; committed
as the record of the review) and results/row_alignment/all_rows.csv (every row, not committed).
Nothing here changes data/items.jsonl.

Verdicts (8 Dec review with Tom; docs/row_alignment_notes.md), in the `verdict` and `note` columns:
  aligned            read: the right question (list A: near-duplicate MMLU templates)
  translation_error  read: aligned, but the translation changes or damages the question (REVIEW)
  data_damage        MMMLU options damaged by a spreadsheet (fractions -> dates, formulas -> numbers,
                     integers -> floats); detected by option_damage, also in rows nobody read
  false_alarm        read: numbers written differently (words, local time, unit conversions, crore)
  ""                 flagged but not read
`excluded` = the (item, language) pair is in data/exclusions.csv (left out of the analysis).
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import LETTERS, PILOT_DIR, SUBTASKS, load_items, load_mmlu, load_mmmlu

LANGS = ["es", "zh", "ja", "ar", "bn", "sw", "yo"]
NON_LATIN = {"zh", "ja", "ar", "bn"}
MODEL = "sentence-transformers/LaBSE"
SAMPLE_B, N_C, SEED = 5, 15, 20261208
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
DATE_RE = re.compile(rf"^\s*(\d{{1,2}}-({MONTHS})|({MONTHS})-\d{{1,4}})\s*$")
EVALUATED_RE = re.compile(r"^\s*-?\d+\.\d{6,}\s*$")
FLOAT0_RE = re.compile(r"^\s*-?\d+\.0\s*$")

# Calls from reading the flagged rows (8 Dec). Rows read and not listed: aligned (list A) or
# false_alarm (lists B, C). "excluded" ones are in data/exclusions.csv.
REVIEW = {
    ("zh", "formal_logic/37"): ("translation_error", "'if' -> 'only if' (只有…才); antecedent and gold change"),
    ("ja", "formal_logic/80"): ("translation_error", "'not a necessary condition' -> 'not a condition'; gold unclear"),
    ("ar", "high_school_mathematics/112"): ("translation_error", "'even' dropped; answer 45 -> 90"),
    ("bn", "college_mathematics/27"): ("translation_error", "vertices 'on the circle' -> 'at the centre'; different problem"),
    ("bn", "college_mathematics/99"): ("translation_error", "the map's points garbled; different problem"),
    ("bn", "college_mathematics/26"): ("translation_error", "'j days' -> 'a few days' (variable lost); question duplicated"),
    ("yo", "college_mathematics/38"): ("translation_error", "statement 1 is mojibake"),
    ("es", "global_facts/37"): ("translation_error", "year 2015 -> 2012"),
    ("bn", "abstract_algebra/4"): ("translation_error", "formula order garbled; still answerable"),
    ("bn", "college_mathematics/95"): ("translation_error", "∩ -> θ; still answerable"),
    ("bn", "college_mathematics/93"): ("translation_error", "|x| + |y| -> |x। + |y।; still answerable"),
    ("zh", "high_school_mathematics/60"): ("translation_error", "growth sentence garbled; still answerable"),
    ("zh", "college_mathematics/70"): ("translation_error", "adds the cone-volume formula (a hint); still answerable"),
    ("zh", "high_school_mathematics/79"): ("translation_error", "adds 365-day year and 31-day January; still answerable"),
    ("ar", "high_school_mathematics/46"): ("translation_error", "stray '$' in '19$'; still answerable"),
    ("ja", "abstract_algebra/0"): ("translation_error", "stray full-width 'ｂ' in 'sqrtｂ(3)'; still answerable"),
    ("bn", "world_religions/53"): ("false_alarm", "200 million = 20 কোটি (crore): correct"),
}
OUT_FLAGS = PILOT_DIR / "docs" / "row_alignment_flags.csv"
OUT_DIR = PILOT_DIR / "results" / "row_alignment"


def full_text(question: str, options: list[str]) -> str:
    return question + "\n" + "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))


def norm_digits(text: str) -> str:
    """Every Unicode decimal digit -> its ASCII digit (০ -> 0, ٣ -> 3, ７ -> 7)."""
    return "".join(str(unicodedata.decimal(ch)) if unicodedata.category(ch) == "Nd" else ch for ch in text)


def digit_runs(text: str) -> Counter:
    """Multiset of maximal digit runs after norm_digits; separators split runs, so 0,16 == 0.16."""
    return Counter(re.findall(r"[0-9]+", norm_digits(text)))


def option_damage(en_options: list[str], tr_options: list[str]) -> list[str]:
    """Spreadsheet damage in MMMLU options: 'date' (1/2 -> 2-Jan), 'evaluated' (-sqrt(34) -> -5.830951895),
    'int->float' (45 -> 45.0)."""
    out = set()
    for e, t in zip(en_options, tr_options):
        if DATE_RE.match(t) and not DATE_RE.match(e):
            out.add("date")
        if EVALUATED_RE.match(t) and not EVALUATED_RE.match(e):
            out.add("evaluated")
        if FLOAT0_RE.match(t) and re.fullmatch(r"\s*-?\d+\s*", e):
            out.add("int->float")
    return sorted(out)


def latin_tokens(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z]+", unicodedata.normalize("NFKC", text))}


def own_vs_other(sim: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sim[i, j] = similarity of translated row i to English row j (square, same subject).
    Returns (sim_own, best_other_row, margin = sim_own - sim[i, best_other_row])."""
    own = np.diag(sim).copy()
    other = sim.copy()
    np.fill_diagonal(other, -np.inf)
    best = other.argmax(1)
    return own, best, own - other[np.arange(len(sim)), best]


def _fmt(c: Counter) -> str:
    return " ".join(sorted(c.elements(), key=lambda x: (len(x), x)))


def embed(texts: list[str], cache: Path, model) -> np.ndarray:
    if cache.exists():
        e = np.load(cache)
        if len(e) == len(texts):
            return e
    e = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    np.save(cache, e)
    return e


def build(model=None) -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL, device="cpu")
    study = {it.item_id for it in load_items()}
    mmlu = {s: load_mmlu(s) for s in SUBTASKS}
    en_texts = [full_text(r["question"], r["options"]) for s in SUBTASKS for r in mmlu[s]]
    t0 = time.time()
    en_emb = embed(en_texts, OUT_DIR / "emb_en.npy", model)
    print(f"en: {len(en_texts)} rows embedded ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for lang in LANGS:
        t0 = time.time()
        mm = load_mmmlu(lang)
        tr_texts = [full_text(r["question"], r["options"]) for s in SUBTASKS for r in mm[s]]
        tr_emb = embed(tr_texts, OUT_DIR / f"emb_{lang}.npy", model)
        start = 0
        for s, kind in SUBTASKS.items():
            en, tr = mmlu[s], mm[s]
            n = len(en)
            assert len(tr) == n, (lang, s)
            own, best, margin = own_vs_other(tr_emb[start : start + n] @ en_emb[start : start + n].T)
            start += n
            for i in range(n):
                e_txt = full_text(en[i]["question"], en[i]["options"])
                t_txt = full_text(tr[i]["question"], tr[i]["options"])
                d_en, d_tr = digit_runs(e_txt), digit_runs(t_txt)
                lat = sorted(latin_tokens(t_txt) - latin_tokens(e_txt)) if lang in NON_LATIN else []
                flags = (["labse"] if margin[i] < 0 else []) + (["digits"] if d_en != d_tr else []) + (["latin"] if lat else [])
                rows.append({"item_id": f"{s}/{i}", "lang": lang, "subtask": s, "kind": kind, "row": i,
                             "in_items": f"{s}/{i}" in study, "flagged_by": ";".join(flags),
                             "margin": round(float(margin[i]), 4), "sim_own": round(float(own[i]), 4),
                             "nearest_row": int(best[i]), "sim_nearest": round(float(own[i] - margin[i]), 4),
                             "digits_missing": _fmt(d_en - d_tr), "digits_extra": _fmt(d_tr - d_en),
                             "latin_extra": " ".join(lat), "option_damage": " ".join(option_damage(en[i]["options"], tr[i]["options"])),
                             "en_question": en[i]["question"],
                             "translated_question": tr[i]["question"],
                             "nearest_en_question": en[int(best[i])]["question"],
                             "en_options": " | ".join(en[i]["options"]), "translated_options": " | ".join(tr[i]["options"])})
        print(f"{lang}: {len(tr_texts)} rows ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def assign_review(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["review"] = ""
    df.loc[df.margin < 0, "review"] = "A_misaligned"
    b = (df.review == "") & df.in_items & (df.kind == "reasoning") & df.flagged_by.str.contains("digits")
    rng = np.random.default_rng(SEED)
    for lang in LANGS:
        idx = df.index[b & (df.lang == lang)]
        if lang not in ("bn", "sw") and len(idx) > SAMPLE_B:
            idx = rng.choice(idx, SAMPLE_B, replace=False)
        df.loc[idx, "review"] = "B_translation"
    c = (df.review == "") & (df.flagged_by != "")
    for lang in LANGS:
        idx = df[c & (df.lang == lang)].nsmallest(N_C, "margin").index
        df.loc[idx, "review"] = "C_low_margin"
    return df


def assign_verdicts(df: pd.DataFrame, exclusions: set[tuple[str, str]]) -> pd.DataFrame:
    """verdict, note, excluded (module docstring)."""
    df = df.copy()
    verdict, note = [], []
    for r in df.itertuples():
        v, n = REVIEW.get((r.lang, r.item_id), ("", ""))
        if not v and r.review:
            v, n = ("aligned", "read: near-duplicate template") if r.review == "A_misaligned" else ("false_alarm", "read")
        if r.option_damage:
            if v == "translation_error":
                n += f"; also options: {r.option_damage}"
            elif r.flagged_by:
                v, n = "data_damage", f"options: {r.option_damage}" + ("" if r.review else " (auto, not read)")
        verdict.append(v if r.flagged_by else "")
        note.append(n if r.flagged_by else "")
    df["verdict"], df["note"] = verdict, note
    df["excluded"] = [(i, l) in exclusions for i, l in zip(df.item_id, df.lang)]
    return df


def longest_run(flags: np.ndarray) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def summary(df: pd.DataFrame) -> None:
    print("\nper language (all 1,404 rows; [in the 760 study items])")
    for lang, g in df.groupby("lang", sort=False):
        s = g[g.in_items]
        runs = max(longest_run((h.sort_values("row").margin < 0).to_numpy()) for _, h in g.groupby("subtask"))
        b_all = (s.kind == "reasoning") & s.flagged_by.str.contains("digits")
        print(f"  {lang}: labse {int((g.margin < 0).sum()):3} [{int((s.margin < 0).sum()):3}]  "
              f"digits {int(g.flagged_by.str.contains('digits').sum()):3} [{int(s.flagged_by.str.contains('digits').sum()):3}]  "
              f"latin {int(g.flagged_by.str.contains('latin').sum()):3} [{int(s.flagged_by.str.contains('latin').sum()):3}]  "
              f"reasoning-item digit mismatches {int(b_all.sum()):3}  longest run of labse flags {runs}  "
              f"margin p1/p5/median {g.margin.quantile(.01):.3f}/{g.margin.quantile(.05):.3f}/{g.margin.median():.3f}")
    print("\nreview lists:", df.review.value_counts().to_dict())
    if "verdict" in df:
        f = df[df.flagged_by != ""]
        print("verdicts (flagged rows):", f.verdict.replace("", "(not read)").value_counts().to_dict())
        print("excluded pairs found among flagged rows:", int(f.excluded.sum()))


def main() -> None:
    from analysis.common import load_exclusions

    df = assign_verdicts(assign_review(build()), load_exclusions())
    df.to_csv(OUT_DIR / "all_rows.csv", index=False)
    summary(df)
    order = {"A_misaligned": 0, "B_translation": 1, "C_low_margin": 2, "": 3}
    flagged = df[df.flagged_by != ""].assign(_o=lambda d: d.review.map(order)).sort_values(["_o", "lang", "margin"])
    cols = ["review", "verdict", "excluded", "note", "item_id", "lang", "in_items", "kind", "flagged_by", "margin",
            "sim_own", "nearest_row", "sim_nearest", "digits_missing", "digits_extra", "latin_extra", "option_damage",
            "en_question", "translated_question",
            "nearest_en_question", "en_options", "translated_options"]
    flagged[cols].to_csv(OUT_FLAGS, index=False)
    print(f"wrote {len(flagged)} flagged rows to {OUT_FLAGS.relative_to(PILOT_DIR)} and all rows to "
          f"{(OUT_DIR / 'all_rows.csv').relative_to(PILOT_DIR)}")


if __name__ == "__main__":
    main()
