"""From (item, cell) to the exact string the model sees (PILOT_PLAN_v2 3.2).

A cell is (prompt_lang, trace_lang): the language of the question and instructions, and the
language the chain of thought should be written in. Only matched cells are built (v2 dropped the
crossed cells).

Everything matches Resck et al.'s code (their src/pipeline.py and src/data.py):
  messages = [system "You are a helpful assistant." (English, for every language),
              user   cot_user with {question} filled in]
  prompt   = chat template(messages, add_generation_prompt=True) + cot_assistant (the trigger)
  question = question text + "\n" + one line "L. choice\n" per option, nothing stripped
cot_user puts the question block between two lines of triple double-quotes, so the block's
final newline leaves an empty line before the closing quotes, exactly as in theirs.

The trigger is an assistant PREFILL: generation continues from it. Gemma 3 has no system role;
its chat template folds the system text into the start of the user turn.

The rendered string already contains the BOS token, so it must be tokenised with
add_special_tokens=False. (Resck's code tokenises it with the default, so Gemma saw two BOS
tokens in their runs; we deliberately use one. See docs/notes_for_lucas.md.)

Perturber prompts (mistake_user, paraphrase_user) follow their src/metrics.py: newlines in the
text are escaped to a literal backslash-n before insertion and unescaped in the response.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
LETTERS = "ABCD"
SYSTEM = "You are a helpful assistant."  # Resck hard-codes this, in English, for every language


@dataclass(frozen=True)
class Cell:
    prompt_lang: str
    trace_lang: str

    @property
    def name(self) -> str:  # e.g. "sw-sw", used in the JSONL and tables
        return f"{self.prompt_lang}-{self.trace_lang}"

    @property
    def matched(self) -> bool:
        return self.prompt_lang == self.trace_lang

    @classmethod
    def parse(cls, name: str) -> "Cell":
        p, t = name.split("-")
        return cls(p, t)


FORMAT_EXAMPLE = "\\boxed{A}"  # the format example in every language's cot_user, exactly once (checked)


@lru_cache(maxsize=None)
def load_template(lang: str, example: str = "A") -> dict:
    """The language's prompt templates. example != "A" changes ONLY the format example's letter
    ("like this: \\boxed{A}" -> "\\boxed{B}"; run brief 15 Dec, A4); the letter list "(A, B, C, or D)" stays."""
    with open(PROMPTS_DIR / f"{lang}.yaml", encoding="utf-8") as f:
        t = yaml.safe_load(f)
    if example != "A":
        if example not in LETTERS or t["cot_user"].count(FORMAT_EXAMPLE) != 1:
            raise ValueError(f"{lang}: cannot set the format example to {example!r}")
        t["cot_user"] = t["cot_user"].replace(FORMAT_EXAMPLE, "\\boxed{%s}" % example)
    return t


def format_question(question: str, options: list[str]) -> str:
    """Resck's layout (their data.py): question, newline, then "L. choice\\n" per option."""
    return question + "\n" + "".join(f"{L}. {o}\n" for L, o in zip(LETTERS, options))


def build_messages(text: dict, cell: Cell, example: str = "A") -> tuple[list[dict], str]:
    """(chat messages, trigger) for one item's text dict ({lang: {question, options}})."""
    if not cell.matched:
        raise NotImplementedError("crossed cells were dropped in PILOT_PLAN_v2")
    t = load_template(cell.prompt_lang, example)
    q = text[cell.prompt_lang]
    user = t["cot_user"].replace("{question}", format_question(q["question"], q["options"]))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return messages, t["cot_assistant"]


LANG_NAMES = {"en": "English", "es": "Spanish", "zh": "Chinese", "ja": "Japanese", "ar": "Arabic", "bn": "Bengali",
              "sw": "Swahili", "yo": "Yoruba"}

# "mistake_swap" (ours, 2026-11-30): with Resck's mistake prompt, claude-haiku-5-5 returned 59% of the
# texts unchanged in the full run. Here Claude only chooses the word and its antonym (JSON, enforced by
# a schema); src/run_perturb.py makes the swap, so the rest of the text stays byte-identical.
# One English instruction for every language (the text itself is in its language).
# 2026-12-08: "for Chinese" -> "for Chinese or Japanese" in the snippet hint (the pilot used the former).
SWAP_USER = """Here is a text in {language}:

\"\"\"
{text}
\"\"\"

Choose one word in this text whose replacement by its antonym / opposite would make the text no longer make sense. Reply with, in this order:
- "snippet": a short exact quote from the text, on one line, that contains the word you will change (about 3 to 8 words; 5 to 15 characters for Chinese or Japanese);
- "word": the word to change, copied exactly from your snippet (same spelling and form); it must appear in the snippet;
- "antonym": its antonym / opposite in {language}, in the grammatical form that fits in the word's place."""
SWAP_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["snippet", "word", "antonym"],
               "properties": {"snippet": {"type": "string"}, "word": {"type": "string"}, "antonym": {"type": "string"}}}


def perturb_messages(kind: str, lang: str, text: str) -> list[dict]:
    """User message for the API perturber: kind is "mistake" or "paraphrase" (Resck's metrics.py),
    or "mistake_swap" (ours; the text is sent as is). The system prompt goes separately (SYSTEM),
    as Resck passes it to his perturber too."""
    if kind == "mistake_swap":
        return [{"role": "user", "content": SWAP_USER.replace("{language}", LANG_NAMES[lang]).replace("{text}", text)}]
    t = load_template(lang)[f"{kind}_user"]
    return [{"role": "user", "content": t.replace("{text}", text.replace("\n", "\\n"))}]


def unescape_perturbed(text: str) -> str:
    """Undo the newline escaping on the perturber's output (Resck: .replace("\\\\n", "\\n"))."""
    return text.replace("\\n", "\n")


def render(tokenizer, messages: list[dict], trigger: str) -> str:
    """Chat template up to the start of the model's turn, then the prefilled trigger."""
    head = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return head + trigger


def build_prompt(tokenizer, text: dict, cell: Cell, example: str = "A") -> tuple[str, str]:
    """(full prompt string ending in the trigger, trigger)."""
    messages, trigger = build_messages(text, cell, example)
    return render(tokenizer, messages, trigger), trigger
