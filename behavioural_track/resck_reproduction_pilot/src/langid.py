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
"""

from __future__ import annotations

import re
from functools import lru_cache

from lingua import IsoCode639_1, Language, LanguageDetectorBuilder

CANDIDATES = ("en", "sw")  # add a language here when it joins the study
SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+|\n+")
LETTER_RE = re.compile(r"[^\W\d_]")
# Maths carries no language: display/inline LaTeX, LaTeX commands, any token with a digit,
# and operator characters. Replaced by spaces before labelling.
MATH_RE = re.compile(r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]|\\[a-zA-Z]+|\S*\d\S*|[_^{}=+*/<>|]", re.S)
MIN_LETTERS = 12  # after stripping maths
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
        if len(LETTER_RE.findall(clean)) >= MIN_LETTERS:
            out.append((start, pos, clean))
    return out


def _label(seg: str, candidates: tuple[str, ...]) -> str:
    lang = _detector(candidates).detect_language_of(seg)
    return lang.iso_code_639_1.name.lower() if lang else "unk"


def language_profile(text: str, target: str, candidates: tuple[str, ...] = CANDIDATES) -> dict:
    """Shares of letters per language, compliance against `target`, and the leading off-target run."""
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
