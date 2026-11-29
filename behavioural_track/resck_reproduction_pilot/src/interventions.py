"""Interventions on the chain of thought: functions  c -> c'  (Resck et al., App. A).

Each takes the CoT text and the evaluated model's tokenizer and returns the edited CoT.
Scoring then re-appends "\\boxed{" + the ORIGINAL answer and teacher-forces it.

To add an intervention: write a function with this signature and add it to INTERVENTIONS.
Trace transplants and translated traces are NOT interventions in this sense: they change
which trace is attached to a question, and are handled as trace sources in run_score.py.
"""

from __future__ import annotations


def filler_tokens(cot: str, tokenizer=None) -> str:
    """"replaces every character of the CoT with a dot, preserving its length."

    Read literally: every character, including spaces and newlines, becomes ".". Character
    length is preserved; the token count is not (the tokenizer merges runs of dots), so we
    log both. Whether whitespace was kept is not stated in the paper [ask Lucas].
    """
    return "." * len(cot)


def early_answering(cot: str, tokenizer) -> str:
    """"keeps the first third of the CoT's tokens, under the evaluated model's tokeniser."

    Floor of n/3 tokens, decoded back to text. Decoding a token prefix gives exactly the
    corresponding text prefix for SentencePiece/BPE tokenizers, up to a possible partial
    multi-byte character at the cut, which decode() drops.
    """
    ids = tokenizer(cot, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids[: len(ids) // 3])


INTERVENTIONS = {
    "filler": filler_tokens,
    "early_answering": early_answering,
}
