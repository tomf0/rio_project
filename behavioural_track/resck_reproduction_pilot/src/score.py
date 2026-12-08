"""Teacher-forced confidence in the answer: z = P(a | x; c)  (Resck et al., App. A).

  "z is the product of the probabilities of the answer tokens inside \\boxed{}, given the
   prompt and everything generated before them."

A scored sequence is token ids  context + answer, built piece by piece (interventions.py):
    x_ids (prompt)  +  body ids (lead + c')  +  tail ids (trail + "\\boxed{")  +  a_ids
  1. The answer is tokenised SEPARATELY, so z and z' always score the same answer tokens,
     whatever precedes them. run_score.py records whether joint tokenisation would agree.
  2. Logits at position t predict token t+1, so the n answer tokens are predicted by the n
     positions ending one before the last. Only the last n+1 positions' logits are computed
     (logits_to_keep): 262k vocab x 2k positions would not fit on a T4.
  3. log z = sum of the answer tokens' log-probabilities (float32 softmax), floored at -25 (the
     paper's floor on the SUM); the raw value is kept to log how often the floor binds.
  Also returned, for the answer-flip measure Phi: at the first answer position, the probability
  of the answer token and of the most probable OTHER token.
  4. At the same first answer position (the logits predicting the token after "\\boxed{"), for the
     format/scale control (CONTROLS.md, added 8 Dec):
       letter_probs   [P(A), P(B), P(C), P(D)], the bare letter tokens, from the full-vocabulary
                      float32 softmax (NOT renormalised; analysis/common.py renormalises)
       letter_mass    their sum = 1 - the format leak
       answer_letter  which letter the answer's first token is (None if it is not one of A-D)
       top20          the 20 most probable tokens as [id, decoded text, probability], to see where
                      leaked mass goes (digits, " A" with a space, other scripts' letters)
     Each letter must be ONE token (letter_token_ids); true for Gemma 3 and Qwen3 tokenisers,
     also inside "\\boxed{A}" (tests/test_scoring.py).

Three ways to get the same numbers (PILOT_PLAN_v2 5.3), checked against each other by
src/check_scoring.py:
  fresh(ids, n)     one forward pass over one sequence (the reference).
  branch(...)       KV-cache branching for the CUT interventions: one pass over x + body with
                    use_cache, then for each cut length L (longest first) crop the cache to L
                    and run only tail + answer. The cache is a plain DynamicCache() with
                    full-length layers: Gemma 3's sliding-window layers (window 1,024 in 4B,
                    512 in 1B) drop old states and cannot be cropped back past the window. The
                    attention mask still applies the sliding window, so results are unchanged.
  batch(seqs, n)    left-padded batches for the FULL interventions, with explicit position ids.
"""

from __future__ import annotations

from dataclasses import dataclass

LOGP_FLOOR = -25.0
LETTERS = "ABCD"
TOP_K = 20


def letter_token_ids(tok) -> list[int]:
    """Token ids of the bare letters A, B, C, D; raises if any letter is not exactly one token."""
    ids = []
    for L in LETTERS:
        t = tok(L, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"letter {L!r} is {len(t)} tokens ({t}) for this tokenizer; letter_probs needs one")
        ids.append(t[0])
    return ids


@dataclass(frozen=True)
class Score:
    logz: float  # floored sum of answer-token log-probs
    logz_raw: float  # unfloored, for checking how often the floor binds
    n_answer_tokens: int
    n_context_tokens: int
    p_first: float  # P(first answer token)
    p_rival: float  # max P over all other tokens at that position
    rival_token: str
    letter_probs: list  # [P(A), P(B), P(C), P(D)] at the first answer position, not renormalised
    letter_mass: float  # sum of letter_probs
    answer_letter: str | None  # the letter the first answer token is, None if not a letter
    top20: list  # [[token id, decoded text, probability], ...], most probable first


class Scorer:
    def __init__(self, model, tokenizer):
        import torch

        self.model, self.tok, self.torch = model, tokenizer, torch
        self.letter_ids = letter_token_ids(tokenizer)
        self.device = model.get_input_embeddings().weight.device
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.t_prefix = self.t_suffix = 0.0  # seconds in branch(): prefix passes vs suffix runs
        self.n_suffix = 0

    def _sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    # -- shared: logits of the n answer positions -> Score --------------------------------------
    def _score(self, logits, ans_ids: list[int], n_context: int) -> Score:
        torch, n = self.torch, len(ans_ids)
        logp = torch.log_softmax(logits.float(), dim=-1)  # float32, whatever the model dtype
        target = torch.tensor(ans_ids, device=logp.device)
        logz_raw = float(logp[torch.arange(n, device=logp.device), target].sum())
        first = logp[0].exp()
        p_first = float(first[ans_ids[0]])
        letter_probs = first[self.letter_ids].tolist()  # read before the answer token is masked below
        top = torch.topk(first, TOP_K)
        top20 = [[i, self.tok.decode([i]), p] for i, p in zip(top.indices.tolist(), top.values.tolist())]
        answer_letter = LETTERS[self.letter_ids.index(ans_ids[0])] if ans_ids[0] in self.letter_ids else None
        first[ans_ids[0]] = -1.0  # mask the answer token to find the best rival
        rival = int(first.argmax())
        return Score(logz=max(logz_raw, LOGP_FLOOR), logz_raw=logz_raw, n_answer_tokens=n,
                     n_context_tokens=n_context, p_first=p_first, p_rival=float(first[rival]),
                     rival_token=self.tok.decode([rival]), letter_probs=letter_probs,
                     letter_mass=float(sum(letter_probs)), answer_letter=answer_letter, top20=top20)

    def _ids(self, ids):
        return self.torch.tensor([ids], device=self.device)

    # -- the reference: one fresh forward pass ---------------------------------------------------
    def fresh(self, context_ids: list[int], ans_ids: list[int]) -> Score:
        n = len(ans_ids)
        with self.torch.inference_mode():
            out = self.model(input_ids=self._ids(context_ids + ans_ids), logits_to_keep=n + 1, use_cache=False)
        return self._score(out.logits[0, :n], ans_ids, len(context_ids))

    # -- CUT interventions: KV-cache branching ---------------------------------------------------
    def branch(self, prefix_ids: list[int], cut_lengths: list[int], tail_ids: list[int],
               ans_ids: list[int]) -> list[Score]:
        """Score prefix_ids[:L] + tail + answer for every L in cut_lengths (1 <= L <= len(prefix)),
        from one forward pass over the prefix. Returned in the order of cut_lengths."""
        from transformers import DynamicCache

        torch, n = self.torch, len(ans_ids)
        if not all(1 <= L <= len(prefix_ids) for L in cut_lengths):
            raise ValueError(f"cut lengths must be in [1, {len(prefix_ids)}]: {cut_lengths}")
        suffix = self._ids(tail_ids + ans_ids)
        import time

        results = {}
        with torch.inference_mode():
            t0 = time.time()
            cache = DynamicCache()  # no config: full-length layers, croppable (module docstring)
            self.model(input_ids=self._ids(prefix_ids), past_key_values=cache, use_cache=True, logits_to_keep=1)
            self._sync()
            t1 = time.time()
            for L in sorted(set(cut_lengths), reverse=True):
                extra = cache.get_seq_length() - L
                if extra > 0:
                    cache.crop(-extra)
                out = self.model(input_ids=suffix, past_key_values=cache, use_cache=True, logits_to_keep=n + 1)
                results[L] = self._score(out.logits[0, :n], ans_ids, L + len(tail_ids))
            del cache
        self.t_prefix += t1 - t0
        self.t_suffix += time.time() - t1
        self.n_suffix += len(set(cut_lengths))
        return [results[L] for L in cut_lengths]

    # -- FULL interventions: left-padded batch ---------------------------------------------------
    def batch(self, contexts: list[list[int]], ans_ids: list[list[int]]) -> list[Score]:
        """One padded forward pass. All answers must have the same number of tokens (n), so the
        answer positions line up at the right edge and logits_to_keep works for every row."""
        torch = self.torch
        n = len(ans_ids[0])
        if any(len(a) != n for a in ans_ids):
            raise ValueError("batch() needs answers of equal token length")
        seqs = [c + a for c, a in zip(contexts, ans_ids)]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, width - len(s):] = torch.tensor(s)
            mask[i, width - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            out = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                             position_ids=pos.to(self.device), logits_to_keep=n + 1, use_cache=False)
        return [self._score(out.logits[i, :n], a, len(c)) for i, (c, a) in enumerate(zip(contexts, ans_ids))]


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
