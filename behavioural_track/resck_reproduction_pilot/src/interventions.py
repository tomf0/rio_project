"""Interventions on the chain of thought (PILOT_PLAN_v2 3.3): edit the core c, keep the rest.

A valid generation's cot is split as lead + core + trail (parse.split_cot, Resck's boundaries).
Scoring builds, for each intervention,
        prompt  +  lead + c'  +  trail + "\\boxed{"  +  answer
and teacher-forces the ORIGINAL answer. Token ids are built piece by piece (score.py):
        x_ids = tok(prompt)        body_ids = tok(lead + core)        tail_ids = tok(trail + BOX)
lead and core are tokenised together so the boundary token is the natural one (" First" stays one
token); `n_lead` counts the tokens lying wholly inside lead, and the core's tokens are the rest.
n_c = number of core tokens (for "\\n\\n"-style leads this equals len(tok(core)), Resck's count).

Two kinds of intervention:
  CUT   keep the first k core tokens. Scored by KV-cache branching from one pass over
        x + body (score.py), so all cut points cost one forward pass together.
          early_tok_f     k = floor(f * n_c), f in {0, 1/4, 1/3, 1/2, 3/4}; f = 1/3 is Resck's
                          Early Answering, f = 0 the no-CoT point.
          early_sent_1/3  k = tokens up to the end of sentence floor(S/3) of the core's S
                          sentences (0 if S < 3, i.e. the no-CoT point; logged).
  FULL  a new token sequence for lead + c', scored in batches.
          filler_char     c' = "." * len(core): Resck's Filler Tokens (every character, spaces too)
          filler_tok      tok(lead) + n_c copies of FILLER_UNIT (" .", one token per repeat)
          filler_tok_0.5  the same with floor(n_c / 2) copies   } dose-response for length
          filler_tok_2    the same with 2 n_c copies            } (CONTROLS.md, added 8 Dec)
          placebo_format  c' = core with every run of blank lines collapsed to one line break
                          ("\n\n" -> "\n"): whitespace only, no word changed, so reliance should not
                          change (prediction: dlogp ~ 0 in every language). On the 30 Nov pilot traces
                          it changes 97-100% of traces and a median 0.9-1.8% of tokens per language.
                          A trace with no blank line is unchanged (edit_changed = False): exclude it.
          mistake         c' = the API perturber's one-word antonym edit of the core (S2)
          paraphrase      c' = paraphrased first 75% + Gemma's continuation (S2 + S3)
          filler_tok_match13  tok(lead) + k copies of FILLER_UNIT, k = early_tok_1/3's kept core tokens for
                          that trace: filler of exactly the cut's length, no content (brief 15 Dec, A7).
                          Scored like the other FULL rows: x + lead + fillers + trail + "\\boxed{" + answer,
                          the same context shape as early_tok_1/3 with its kept tokens replaced.
          regen_placebo   c' = placebo_text(paraphrase's first-75% prefix) + the model's own greedy
                          continuation (S3, src/run_continue.py; brief 15 Dec, A5): paraphrase's
                          regeneration with a whitespace-only edit instead of a rewrite. A prefix with no
                          blank line is unchanged by the edit: not continued, logged (invalid row).

Sentences: split after . ! ? and the Arabic question mark (U+061F) followed by whitespace, after 。！？ and the danda ।, and at
newlines; a piece with no letters ("1.", "**") is joined to the next sentence, so list numbers do
not count as sentences. Splitter version 2 (15 Dec, SENTENCE_SPLITTER): a piece that is only an option
label is joined to the next sentence too. After NFKC (full-width Ａ．/（Ｂ） -> A./(B)) and stripping
whitespace, markdown (* _ ` ~ #), bullets (- • + >) and one leading list number ("1.", "2)"), what is
left must be exactly A-D, optionally in brackets, optionally followed by . ) : or 、 ("* **A.",
"1. **B.", "(C)", "D)"). Model 1's traces have "* **A. text** ..." lines that split after "A.": these
labels were 9-13% of version-1 "sentences". Roman numerals (I., II.) and non-Latin labels are not
joined (Tom, 15 Dec). Version 1 (join_labels=False) is what gemma3_4b_main was scored with.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from functools import lru_cache
from dataclasses import dataclass
from fractions import Fraction

FILLER_UNIT = " ."  # one token per repeat (Gemma 3: id 783, Qwen3: id 659); checked by filler_unit_id()
EARLY_FRACTIONS = {"0": Fraction(0), "0.25": Fraction(1, 4), "1/3": Fraction(1, 3),
                   "0.5": Fraction(1, 2), "0.75": Fraction(3, 4)}
CUT = [f"early_tok_{f}" for f in EARLY_FRACTIONS] + ["early_sent_1/3"]
FULL = ["filler_char", "filler_tok", "filler_tok_0.5", "filler_tok_2", "placebo_format", "mistake", "mistake_swap",
        "paraphrase", "filler_tok_match13", "regen_placebo"]
FILLER_DOSES = {"filler_tok": Fraction(1), "filler_tok_0.5": Fraction(1, 2), "filler_tok_2": Fraction(2)}
EXTERNAL = ("mistake", "mistake_swap", "paraphrase", "regen_placebo")  # c' comes from S2 / S3
INTERVENTIONS = CUT + FULL
ALIASES = {"filler": "filler_char", "early_answering": "early_tok_1/3"}  # v1 names

SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?\u061f])\s+|(?<=[。！？।])\s*|\n+")
LETTER_RE = re.compile(r"[^\W\d_]")
SENTENCE_SPLITTER = 2  # stored with n_sentences (trace_stats); 1 = before option labels were joined
LABEL_STRIP_RE = re.compile(r"[\s*_`~#\-•+>]+")
LIST_NUMBER_RE = re.compile(r"^\d+[.)]")
OPTION_LABEL_RE = re.compile(r"^[(\[]?[A-D][.):、\]]?\)?$")


def is_option_label(piece: str) -> bool:
    """True if the piece is only an option label such as "* **A." or "（Ｂ）" (module docstring)."""
    t = LABEL_STRIP_RE.sub("", unicodedata.normalize("NFKC", piece))
    t = LABEL_STRIP_RE.sub("", LIST_NUMBER_RE.sub("", t, count=1))
    return bool(OPTION_LABEL_RE.match(t))


def canonical(name: str) -> str:
    name = ALIASES.get(name, name)
    if name not in INTERVENTIONS and name != "none":
        raise KeyError(f"unknown intervention {name!r}; known: {INTERVENTIONS}")
    return name


# -----------------------------------------------------------------------------
# Tokenised trace
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class TraceTokens:
    lead: str
    core: str
    trail: str
    body_ids: list[int]  # tok(lead + core)
    n_lead: int  # leading tokens wholly inside `lead`
    core_ends: list[int]  # for each core token, its end offset in characters within `core`

    @property
    def n_core(self) -> int:
        return len(self.body_ids) - self.n_lead

    def core_text(self, k: int, tok) -> str:
        """Text of the first k core tokens (what a cut intervention leaves of c)."""
        return tok.decode(self.body_ids[self.n_lead : self.n_lead + k])


def tokenize_trace(tok, lead: str, core: str, trail: str) -> TraceTokens:
    enc = tok(lead + core, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    n_lead = 0
    while n_lead < len(ids) and offsets[n_lead][1] <= len(lead):
        n_lead += 1
    core_ends = [max(0, end - len(lead)) for _, end in offsets[n_lead:]]
    return TraceTokens(lead, core, trail, ids, n_lead, core_ends)


def filler_unit_id(tok) -> int:
    ids = tok(FILLER_UNIT * 64, add_special_tokens=False)["input_ids"]
    if len(set(ids)) != 1 or len(ids) != 64:
        raise ValueError(f"{FILLER_UNIT!r} is not one token per repeat for this tokenizer")
    return ids[0]


# -----------------------------------------------------------------------------
# Sentences
# -----------------------------------------------------------------------------
def sentence_spans(text: str, join_labels: bool = True) -> list[tuple[int, int]]:
    """(start, end) character spans of sentences, whitespace trimmed (module docstring).
    join_labels=False is splitter version 1 (model 1's scores), kept for analysis/splitter_compare.py."""
    pieces, pos = [], 0
    for m in SENT_BOUNDARY_RE.finditer(text):
        if m.start() > pos:
            pieces.append((pos, m.start()))
        pos = max(pos, m.end())
    if pos < len(text):
        pieces.append((pos, len(text)))
    spans, carry = [], None
    for s, e in pieces:
        seg = text[s:e]
        if not seg.strip():
            continue
        s, e = s + len(seg) - len(seg.lstrip()), e - (len(seg) - len(seg.rstrip()))
        piece = text[s:e]  # this piece alone, before any carried letterless prefix
        if carry is not None:
            s, carry = carry, None
        if not LETTER_RE.search(piece) or (join_labels and is_option_label(piece)):
            carry = s  # no letters, or only an option label: join to the next sentence
            continue
        spans.append((s, e))
    if carry is not None:  # trailing letterless / label piece: attach to the last sentence
        if spans:
            spans[-1] = (spans[-1][0], len(text.rstrip()))
        else:
            spans.append((carry, len(text.rstrip())))
    return spans


# -----------------------------------------------------------------------------
# CUT interventions: number of core tokens kept
# -----------------------------------------------------------------------------
def cut_point(name: str, tt: TraceTokens) -> int:
    if name.startswith("early_tok_"):
        return math.floor(EARLY_FRACTIONS[name.removeprefix("early_tok_")] * tt.n_core)
    if name == "early_sent_1/3":
        spans = sentence_spans(tt.core)
        m = len(spans) // 3
        if m == 0:
            return 0
        boundary = spans[m - 1][1]
        return sum(1 for e in tt.core_ends if e <= boundary)
    raise KeyError(name)


# -----------------------------------------------------------------------------
# FULL interventions: token ids for lead + c' (or None if the input is missing)
# -----------------------------------------------------------------------------
def full_body(name: str, tt: TraceTokens, tok, external: dict | None = None) -> tuple[list[int], str] | None:
    """(ids of lead + c', c' text). `external` holds the S2/S3 texts: {"mistake" | "mistake_swap" |
    "paraphrase" | "regen_placebo": core text}; a missing one returns None (not scorable yet)."""
    if name == "filler_char":
        c = "." * len(tt.core)
    elif name in FILLER_DOSES or name == "filler_tok_match13":
        n = cut_point("early_tok_1/3", tt) if name == "filler_tok_match13" else math.floor(FILLER_DOSES[name] * tt.n_core)
        ids = tok(tt.lead, add_special_tokens=False)["input_ids"] + [filler_unit_id(tok)] * n
        return ids, FILLER_UNIT * n
    elif name == "placebo_format":
        c = placebo_text(tt.core)
    elif name in EXTERNAL:
        c = (external or {}).get(name)
        if c is None:
            return None
    else:
        raise KeyError(name)
    return tok(tt.lead + c, add_special_tokens=False)["input_ids"], c


BLANK_LINES_RE = re.compile(r"\n{2,}")


def placebo_text(core: str) -> str:
    """placebo_format's c': runs of blank lines collapsed to one line break. Whitespace only."""
    out = BLANK_LINES_RE.sub("\n", core)
    if re.sub(r"\s", "", out) != re.sub(r"\s", "", core):  # cannot happen; guards later edits
        raise AssertionError("placebo_format changed more than whitespace")
    return out


def token_diff(a: list[int], b: list[int]) -> int:
    """Tokens that differ between two id sequences: over difflib's non-equal blocks, the larger
    side of each (a substitution of 2 tokens by 1 counts 2)."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")


# -----------------------------------------------------------------------------
# Text-level versions, used to compare with Resck's code (tests) and for records
# -----------------------------------------------------------------------------
def filler_char_text(core: str) -> str:
    return "." * len(core)


def early_tok_text(core: str, tok, f: Fraction = Fraction(1, 3)) -> str:
    ids = tok(core, add_special_tokens=False)["input_ids"]
    return tok.decode(ids[: math.floor(f * len(ids))])


# -----------------------------------------------------------------------------
# Trace measures (PILOT_PLAN_v2 5.3 item 4)
# -----------------------------------------------------------------------------
def _char_class(ch: str) -> int:
    """0 whitespace, 1 word character, 2 anything else. Word characters as the `regex` module's \\w
    (which nltk uses when installed): letters, combining marks, decimal digits, letter numbers,
    connector punctuation such as "_"."""
    if ch.isspace():
        return 0
    cat = unicodedata.category(ch)
    return 1 if cat[0] in "LM" or cat in ("Nd", "Nl", "Pc") else 2


@lru_cache(maxsize=1)
def _ja_tagger():
    from fugashi import Tagger  # + unidic-lite, as Resck (requirements.txt)

    return Tagger("-Owakati")


def ja_words(text: str) -> list[str]:
    """Japanese words as Resck counts them: fugashi (MeCab, unidic-lite) surfaces, punctuation
    included. No fallback: a silent one would make fertility depend on the machine again
    (see n_words); a missing fugashi raises ImportError."""
    return [w.surface for w in _ja_tagger()(text) if w.surface.strip()]


def n_words(text: str, lang: str) -> int:
    """Resck's word count: fugashi for ja (ja_words); jieba for zh (characters if jieba is missing); otherwise nltk's wordpunct
    rule (runs of word characters, runs of punctuation), written out here so that combining marks
    always count as word characters. nltk under Kaggle's Python 3.13 split Bengali words at every
    vowel sign (883 'words' for a 214-word trace), which made fertility depend on the machine."""
    if lang == "ja":
        return len(ja_words(text))
    if lang == "zh":
        try:
            import jieba

            jieba.setLogLevel(60)
            return len([w for w in jieba.cut(text) if w.strip()])
        except ImportError:
            return len([ch for ch in text if not ch.isspace()])
    count, prev = 0, 0
    for ch in text:
        c = _char_class(ch)
        if c and c != prev:
            count += 1
        prev = c
    return count


def trace_stats(tt: TraceTokens, lang: str) -> dict:
    w = n_words(tt.core, lang)
    return {"n_cot_tokens": tt.n_core, "cot_chars": len(tt.core), "n_sentences": len(sentence_spans(tt.core)),
            "sentence_splitter": SENTENCE_SPLITTER, "n_words": w, "fertility": tt.n_core / w if w else None}
