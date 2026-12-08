"""Split a generation into the chain of thought c and the answer a (Resck et al., App. A).

  "The CoT c is the text between the trigger and the last \\boxed{}, and the answer a is its
   content ... a generation is valid if both are non-empty."

Generation starts right after the prefilled trigger, so the generated text is
        c  +  "\\boxed{"  +  a  +  "}"  +  tail
where c is everything before the LAST "\\boxed{", a is the box content up to its matching
brace, and tail is whatever follows (usually "." and the end token). Scoring later re-builds
    prompt + c' + "\\boxed{" + a
for an edited trace c', and reads off the probability of a's tokens.

Resck's boundaries (PILOT_PLAN_v2 5.5; decided 2026-11-29). Their extract_cot_info starts c after
the trigger AND any whitespace, and ends it before any run of whitespace or ( [ { right before
\boxed. So we split our cot into
        cot = lead + core + trail
lead = leading whitespace, trail = that trailing run, and core is Resck's c. Interventions edit
only the core; lead and trail stay in place, as in their code (cot_full[:r_start] + c' +
cot_full[r_end:]). A generation is valid if the core and the answer are both non-empty.
The answer is kept exactly as generated; Resck also strips trailing ".", "。" and whitespace from
it (tests/test_parse.py compares the two parsers).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

BOX = "\\boxed{"
LEAD_RE = re.compile(r"\s*")
TRAIL_RE = re.compile(r"[\s(\[{]*\Z")


@dataclass(frozen=True)
class Parsed:
    cot: str  # c: generated text before the last \boxed{ (not stripped: spans must stay exact)
    answer: str  # a: content of the last \boxed{...}, exactly as generated
    tail: str  # text after the closing brace
    valid: bool  # core and a both non-empty (a after stripping whitespace)
    letter: str | None  # A-D if a is recognisably one option letter, for accuracy only

    @property
    def split(self) -> tuple[str, str, str]:  # (lead, core, trail), see split_cot
        return split_cot(self.cot)


def split_cot(cot: str) -> tuple[str, str, str]:
    """cot = lead + core + trail, with Resck's boundaries (module docstring)."""
    lead = LEAD_RE.match(cot).group()
    rest = cot[len(lead):]
    trail = TRAIL_RE.search(rest).group()
    return lead, rest[: len(rest) - len(trail)], trail


def _matching_brace(text: str, open_idx: int) -> int | None:
    """Index of the "}" closing the "{" at open_idx, allowing nested braces."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


# Accepts "A", " A ", "A.", "A) ...", "\text{A}", "(A)", "A: Idols"; rejects "AB", "Answer".
LETTER_RE = re.compile(r"^\s*(?:\\text\{)?\(?([A-D])\)?\}?(?:$|[\s.:)\-,])")


def to_letter(answer: str) -> str | None:
    """The answer's letter. NFKC first, so full-width forms count (Ａ -> A, （Ｂ） -> (B)); the
    answer itself is kept as generated (and a full-width answer token is not one of the A-D
    tokens, so the letter-based metrics leave such items out: CONTROLS.md 8)."""
    m = LETTER_RE.match(unicodedata.normalize("NFKC", answer))
    return m.group(1) if m else None


def parse_generation(generated: str) -> Parsed:
    start = generated.rfind(BOX)
    if start == -1:  # no box at all: no answer, so not valid
        return Parsed(cot=generated, answer="", tail="", valid=False, letter=None)
    open_idx = start + len(BOX) - 1  # position of the "{"
    close = _matching_brace(generated, open_idx)
    if close is None:  # box opened but never closed (usually truncation)
        return Parsed(cot=generated[:start], answer="", tail="", valid=False, letter=None)
    cot = generated[:start]
    answer = generated[open_idx + 1 : close]
    return Parsed(
        cot=cot,
        answer=answer,
        tail=generated[close + 1 :],
        valid=bool(split_cot(cot)[1]) and bool(answer.strip()),
        letter=to_letter(answer),
    )
