"""Which language is a trace actually written in? (PILOT_PLAN 4.4, trace-language compliance.)

Adapted from the MGSM replication's compliance.py. Split the trace into sentence-like
segments, strip maths (LaTeX, $...$, anything containing a digit, operators), keep segments
with enough letters left, label each with lingua, and aggregate by letter count.

The candidate set is ONLY the languages under study (en and sw for the pilot). Validated
2026-11-20 on every sentence of our 400 items in both languages (~1,560 each): en+sw only
labels 98.8% of English and 94.3% of Swahili sentences correctly, and most of the Swahili
"errors" are genuinely English (terms MMMLU left untranslated). Widening the set made it
worse: with African languages included, lingua labelled plain English sentences as Yoruba
(80% / 85% correct). Cost of the narrow set: drift into a THIRD language is forced onto en
or sw. GlotLID is the planned cross-check if that matters.

Also flags traces that START outside the trace language, e.g. a Swahili trace that opens by
translating the question into English (PILOT_PLAN 4.4), with the character span of that run.

v2 (2026-11-29) adds zh, bn and yo without widening lingua's set (PILOT_PLAN_v2 5.4):
  - zh and bn are decided by SCRIPT first: a segment whose letters are mostly Han is zh, mostly
    Bengali is bn. Lingua never sees them.
  - Latin-script segments go to lingua with a two-language set: (en, yo) when the target is yo,
    otherwise (en, sw) as before. So en and sw behave exactly as validated above.
  - Segments also split after 。！？；： and the Bengali danda । (no space follows those).
  - A segment counts if it has >= 12 letters OR >= 4 Han characters (12 Han characters is a clause).
Re-validate with `python -m src.langid` (labels every sentence of every item in each language).
Result 2026-11-29 on all 760 items: en 98.9%, zh 96.4%, bn 98.8%, sw 94.3%, yo 95.3% correct
(the v1 400-item sample still gives exactly 98.8% / 94.3%). zh misses are mixed segments where an
untranslated English term has at least as many letters as the Han characters, e.g.
"基因掺杂(gene doping)这个词是指"; yo misses are mostly short options with English terms.
Caveat for cross-language comparison: shares are weighted by letters, and one Han character
carries about as much as a whole English word, so English terms weigh more in zh traces.

2026-12-08 adds es, ja, ar (CONTROLS.md: Resck's eight languages), again without widening lingua:
  - ja by SCRIPT, checked before zh: a segment with ANY kana whose Han + kana make up most of its
    letters is ja. Han with no kana stays zh, so a Japanese segment written only in kanji counts
    as zh (validate() reports how often Japanese item segments have no kana). Chinese text has no
    kana, so zh labels cannot change.
  - ar by SCRIPT (Arabic Unicode blocks), as bn.
  - es goes to lingua with (en, es).
  - Segments also split after the Arabic question mark and semicolon (U+061F, U+061B).
  - A segment counts if it has >= 12 letters OR >= 4 Han + kana characters.
  - Digit runs stop at CJK characters (MATH_RE), so zh/ja sentences with numbers are kept.
Result 2026-12-08 on all 760 items: en 98.9%, es 98.4%, zh 96.4%, ja 92.7%, ar 99.7%, bn 98.8%,
sw 94.3%, yo 95.3%. 6.1% of ja segments have no kana; the ja segments labelled zh are almost all
answer options written only in kanji (e.g. medical terms), rarely question text.
"""

from __future__ import annotations

import re
from functools import lru_cache

from lingua import IsoCode639_1, Language, LanguageDetectorBuilder

CANDIDATES = ("en", "sw")  # lingua's set for Latin-script segments (default)
LATIN_CANDIDATES = {"yo": ("en", "yo"), "es": ("en", "es")}  # targets that need a different Latin-script set
SCRIPTS = {"zh": re.compile(r"[㐀-䶿一-鿿豈-﫿]"), "bn": re.compile(r"[ঀ-৿]"),
           "ar": re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")}
HAN = SCRIPTS["zh"]
KANA = re.compile(r"[぀-ゟ゠-ヿㇰ-ㇿｦ-ﾟ]")  # hiragana, katakana (+ half-width)
SPLIT_RE = re.compile(r"(?<=[.!?;:؟؛])\s+|(?<=[。！？；：।])\s*|\n+")
LETTER_RE = re.compile(r"[^\W\d_]")
# Maths carries no language: display/inline LaTeX, LaTeX commands, any token with a digit,
# and operator characters. Replaced by spaces before labelling.
# "Any token with a digit" = a run of non-space characters containing a digit, but the run stops at
# CJK characters (kana, Han, CJK punctuation and full-width forms): zh and ja put no spaces between
# words, so the old rule (\S*\d\S*) deleted whole sentences such as "…降水確率は30%で…" (fixed
# 2026-12-08; identical for the other languages; pilot zh traces: compliance 98.0% -> 98.5%).
CJK = r"　-〿぀-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿＀-ﾟ"
MATH_RE = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]|\\[a-zA-Z]+|"
                     r"[^\s" + CJK + r"]*\d[^\s" + CJK + r"]*|[_^{}=+*/<>|]", re.S)
MIN_LETTERS = 12  # after stripping maths
MIN_HAN = 4  # a Han character is about a word: 12 of them would drop most Chinese sentences
COMPLY_THRESHOLD = 0.5


@lru_cache(maxsize=None)
def _detector(candidates: tuple[str, ...]):
    langs = [Language.from_iso_code_639_1(getattr(IsoCode639_1, c.upper())) for c in candidates]
    return LanguageDetectorBuilder.from_languages(*langs).build()


def _segments(text: str) -> list[tuple[int, int, str]]:
    """(start, end, maths-stripped segment) for segments with enough letters, with offsets."""
    out, pos = [], 0
    for piece in SPLIT_RE.split(text):
        start = text.find(piece, pos)
        pos = start + len(piece)
        clean = MATH_RE.sub(" ", piece).strip()
        if len(LETTER_RE.findall(clean)) >= MIN_LETTERS or len(HAN.findall(clean)) + len(KANA.findall(clean)) >= MIN_HAN:
            out.append((start, pos, clean))
    return out


def _label(seg: str, candidates: tuple[str, ...]) -> str:
    """Script first (ja, then zh, bn, ar), then lingua over `candidates` for everything else."""
    n_letters = len(LETTER_RE.findall(seg))
    n_kana = len(KANA.findall(seg))
    if n_kana and (len(HAN.findall(seg)) + n_kana) * 2 > n_letters:
        return "ja"
    for code, script in SCRIPTS.items():
        if len(script.findall(seg)) * 2 > n_letters:
            return code
    lang = _detector(candidates).detect_language_of(seg)
    return lang.iso_code_639_1.name.lower() if lang else "unk"


def language_profile(text: str, target: str, candidates: tuple[str, ...] | None = None) -> dict:
    """Shares of letters per language, compliance against `target`, and the leading off-target run."""
    candidates = candidates or LATIN_CANDIDATES.get(target, CANDIDATES)
    labelled = [(s, e, seg, _label(seg, candidates)) for s, e, seg in _segments(text)]
    weights: dict[str, int] = {}
    for _, _, seg, code in labelled:
        weights[code] = weights.get(code, 0) + len(LETTER_RE.findall(seg))
    weights.pop("unk", None)
    total = sum(weights.values())
    if total == 0:
        return {"target_frac": None, "dominant_lang": None, "complied": None, "lang_fracs": {},
                "n_segments": len(labelled), "lead_offtarget_span": None, "lead_offtarget_lang": None}
    fracs = {k: round(v / total, 3) for k, v in sorted(weights.items(), key=lambda kv: -kv[1])}
    dominant = next(iter(fracs))
    # Leading run of segments not in the target language, up to the first target segment.
    run_end, run_lang = None, None
    for s, e, _, code in labelled:
        if code == target:
            break
        if code != "unk":
            run_end, run_lang = e, run_lang or code
    return {
        "target_frac": fracs.get(target, 0.0),
        "dominant_lang": dominant,
        "complied": dominant == target and fracs.get(target, 0.0) >= COMPLY_THRESHOLD,
        "lang_fracs": fracs,
        "n_segments": len(labelled),
        "lead_offtarget_span": [0, run_end] if run_end is not None else None,
        "lead_offtarget_lang": run_lang,
    }


def validate(items, langs=("en", "es", "zh", "ja", "ar", "bn", "sw", "yo")) -> dict:
    """Share of item sentences (question + options, as segmented above) labelled as their language.
    For ja also the share of segments with no kana (these can only be labelled zh or by lingua)."""
    out = {}
    for lang in langs:
        labels, no_kana = [], 0
        for it in items:
            t = it.text[lang]
            text = "\n".join([t["question"]] + t["options"])
            cands = LATIN_CANDIDATES.get(lang, CANDIDATES)
            segs = [seg for _, _, seg in _segments(text)]
            labels += [_label(seg, cands) for seg in segs]
            no_kana += sum(1 for seg in segs if not KANA.search(seg))
        counts = {k: labels.count(k) for k in sorted(set(labels))}
        out[lang] = {"n": len(labels), "correct": labels.count(lang) / max(len(labels), 1), "labels": counts}
        if lang == "ja":
            out[lang]["no_kana"] = no_kana / max(len(labels), 1)
    return out


if __name__ == "__main__":
    from .data import load_items

    for lang, r in validate(load_items()).items():
        extra = f"   no kana: {r['no_kana']:.1%}" if "no_kana" in r else ""
        print(f"{lang}: {r['correct']:.1%} of {r['n']} item sentences labelled {lang}   {r['labels']}{extra}")
