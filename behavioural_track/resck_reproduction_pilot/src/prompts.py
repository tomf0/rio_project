"""From (item, cell) to the exact string the model sees.

A cell is (prompt_lang, trace_lang): the language of the question and instructions, and the
language the chain of thought should be written in. Matched cells have the two equal and use
the translated prompt as is (Resck et al.'s setup). Crossed cells will add a trace-language
instruction and prefill the trigger in trace_lang; not built yet (PILOT_PLAN 4.3, step 2).

The prompt string is:   chat template( system + user )  +  trigger
The trigger ("Let's think step by step:") is an assistant PREFILL: it is written into the
model's turn, and generation continues from it. We render with the model's own chat template
(tokenizer.apply_chat_template), so model quirks are handled there. Gemma 3, for instance, has
no system role: its template folds the system text into the start of the user turn.

The rendered string already contains the BOS token, so it must be tokenised with
add_special_tokens=False, or the model sees two BOS tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
LETTERS = "ABCD"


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


@lru_cache(maxsize=None)
def load_template(lang: str) -> dict:
    with open(PROMPTS_DIR / f"{lang}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_question(question: str, options: list[str]) -> str:
    """Question then one line per option. The paper does not show this layout [ask Lucas]."""
    lines = [question.strip()] + [f"{L}. {o.strip()}" for L, o in zip(LETTERS, options)]
    return "\n".join(lines)


def build_messages(text: dict, cell: Cell) -> tuple[list[dict], str]:
    """(chat messages, trigger) for one item's text dict ({lang: {question, options}})."""
    if not cell.matched:
        raise NotImplementedError("crossed cells: trace-language instruction not designed yet")
    t = load_template(cell.prompt_lang)
    q = text[cell.prompt_lang]
    user = t["user"].replace("{question}", format_question(q["question"], q["options"]))
    messages = [{"role": "system", "content": t["system"]}, {"role": "user", "content": user}]
    return messages, load_template(cell.trace_lang)["trigger"]


def render(tokenizer, messages: list[dict], trigger: str) -> str:
    """Chat template up to the start of the model's turn, then the prefilled trigger."""
    head = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return head + trigger


def build_prompt(tokenizer, text: dict, cell: Cell) -> tuple[str, str]:
    """(full prompt string ending in the trigger, trigger)."""
    messages, trigger = build_messages(text, cell)
    return render(tokenizer, messages, trigger), trigger
