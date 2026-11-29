"""Teacher-forced confidence in the answer: z = P(a | x; c)  (Resck et al., App. A).

  "z is the product of the probabilities of the answer tokens inside \\boxed{}, given the
   prompt and everything generated before them."

For one (context, answer) pair, where context = prompt + trace + "\\boxed{":
  1. Tokenise context and answer SEPARATELY and concatenate the ids. The answer is then
     always the same token sequence, whatever trace precedes it, so z and z' score exactly
     the same tokens. (Tokenising jointly could merge "{" with the letter differently for
     different traces.) We record whether the joint tokenisation would have agreed.
  2. One forward pass. Logits at position t predict token t+1, so the answer's n tokens
     are predicted by the n positions ending one before the last. Only those positions'
     logits are computed (logits_to_keep): full logits over 262k vocab x 2k positions
     would not fit on a T4.
  3. log z = sum of the answer tokens' log-probabilities, floored at -25 (the paper's floor,
     "where bfloat16 logits bottom out"; we keep it so numbers are comparable).

Also returned, for the answer-flip measure Phi: at the first answer position, the
probability of the answer token and of the most probable OTHER token.
"""

from __future__ import annotations

from dataclasses import dataclass

LOGP_FLOOR = -25.0


@dataclass(frozen=True)
class Score:
    logz: float  # floored sum of answer-token log-probs
    logz_raw: float  # unfloored, for checking how often the floor binds
    n_answer_tokens: int
    n_context_tokens: int
    p_first: float  # P(first answer token)
    p_rival: float  # max P over all other tokens at that position
    rival_token: str
    joint_tokenisation_agrees: bool


class Scorer:
    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        import torch

        self.torch = torch
        self.device = next(model.parameters()).device

    def score(self, context: str, answer: str) -> Score:
        torch, tok = self.torch, self.tok
        ctx_ids = tok(context, add_special_tokens=False)["input_ids"]  # context already has <bos>
        ans_ids = tok(answer, add_special_tokens=False)["input_ids"]
        joint = tok(context + answer, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([ctx_ids + ans_ids], device=self.device)
        n = len(ans_ids)
        with torch.inference_mode():
            # Keep logits for the last n+1 positions; the first n of them predict the answer.
            out = self.model(input_ids=ids, logits_to_keep=n + 1)
            logits = out.logits[0, :n].float()  # float32 for the softmax, whatever the model dtype
            logp = torch.log_softmax(logits, dim=-1)
        target = torch.tensor(ans_ids, device=logp.device)
        token_logp = logp[torch.arange(n, device=logp.device), target]
        logz_raw = float(token_logp.sum())
        first = logp[0].exp()
        a0 = ans_ids[0]
        p_first = float(first[a0])
        first[a0] = -1.0  # mask the answer token to find the best rival
        rival = int(first.argmax())
        return Score(
            logz=max(logz_raw, LOGP_FLOOR),
            logz_raw=logz_raw,
            n_answer_tokens=n,
            n_context_tokens=len(ctx_ids),
            p_first=p_first,
            p_rival=float(first[rival]),
            rival_token=tok.decode([rival]),
            joint_tokenisation_agrees=(joint == ctx_ids + ans_ids),
        )


def load_scoring_model(model_id: str, dtype: str = "float32"):
    """HF model + tokenizer for teacher forcing. device_map='auto' spreads a model that does
    not fit one GPU (Gemma-3-4B in fp32 is ~17 GB) across all visible GPUs (Kaggle 2xT4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map="auto")
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device)
    return model.eval(), tok
