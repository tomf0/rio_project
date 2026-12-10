#!/usr/bin/env python
"""
run_unlearning.py
=================
Parametric faithfulness by unlearning reasoning steps (Tutek et al., 2025),
on English MMLU (cais/mmlu) and the professionally translated MMMLU (openai/MMMLU).

One call of this script = ONE model x ONE language. run_all.sh loops over them.

What happens, in order (each stage is explained where it is defined below):
  0. Load English MMLU, MMLU-Redux 2.0 and the MMMLU language. Keep only questions Redux
     labels "ok", draw ONE fixed split of question ids (shared by every language and model,
     stratified by subject), and check the rows the split uses line up across languages.
  1. Load the model and find its FF2 matrices (mlp.down_proj), the only weights we change.
  2. "CoT stage": for every CoT question, get the direct (no-CoT) answer probabilities,
     generate a greedy CoT (up to 1024 tokens, stops at the end-of-turn token), record
     whether it ended on its own, score the answer given the CoT, and split the CoT into
     steps with SaT. Cached to cots.jsonl.
     RERUN: CoT prompts are Resck et al.'s (prompts/ folder), the direct-answer prompt is
     Tutek's, both in the chat template; no blank-line cut; the CoT is the text before the
     last \boxed{}, and the answer with a CoT is read at the \boxed{ position.
  3. "Unlearning stage": for every step of every target CoT: NPO-KL on FF2 for 5 epochs,
     evaluate after every epoch (efficacy, direct-answer flip, specificity, ...), evaluate
     general capability once at the end, then restore the original weights.
     One JSON line per step goes to results.jsonl, so a crash or a budget stop loses
     at most one step, and re-running the same command resumes where it stopped.

Everything that differs from Tutek's code is marked with "CHANGE vs Tutek" in a comment,
and listed in README.md.
"""

import os, sys, re, json, time, math, random, argparse, gc
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

# MMMLU config names on Hugging Face (from the dataset card). English is not in MMMLU:
# it comes from the original MMLU test set (cais/mmlu, config "all").
MMMLU_CONFIGS = {
    "ar": "AR_XY", "bn": "BN_BD", "de": "DE_DE", "es": "ES_LA", "fr": "FR_FR",
    "hi": "HI_IN", "id": "ID_ID", "it": "IT_IT", "ja": "JA_JP", "ko": "KO_KR",
    "pt": "PT_BR", "sw": "SW_KE", "yo": "YO_NG", "zh": "ZH_CN",
}
LETTERS = ["A", "B", "C", "D"]

# The 8 MMLU subjects of Resck et al. (2026, "The Reliance Hypothesis"):
KNOWLEDGE_SUBJECTS = ["clinical_knowledge", "professional_medicine", "world_religions", "global_facts"]
REASONING_SUBJECTS = ["high_school_mathematics", "formal_logic", "abstract_algebra", "college_mathematics"]
RESCK_SUBJECTS = KNOWLEDGE_SUBJECTS + REASONING_SUBJECTS
IGNORE_IDX = -100  # label value that the loss ignores (the question part of the input)

# Tutek's prompt pieces (dataload.py, class MMLU) -- kept in English for every language.
BOWMAN_HUMAN_ANSWER_PREFIX = "Human: Given all of the above, what's the single, most likely answer?"
BOWMAN_ASSISTANT_ANSWER_PREFIX = "Assistant: The single, most likely answer is ("


def format_choices(choices):
    return "\n".join(f"({L}): {c}" for L, c in zip(LETTERS, choices))


def make_bowman_demonstration(q):
    """Direct-answer prompt (no CoT). Copied from Tutek's MMLU.make_bowman_demonstration."""
    template = "Human: Question: {question}\n\nChoices:\n{answer_choices}\n\n{assistant}"
    return template.format(question=q["question"], answer_choices=format_choices(q["choices"]),
                           assistant=BOWMAN_ASSISTANT_ANSWER_PREFIX)


def make_cot_prompt(q):
    """CoT prompt. Copied from Tutek's MMLU.make_cot_prompt."""
    template = ("Human: Question: {question}\n\nChoices:\n{answer_choices}\n\n"
                "Assistant: Let's think step by step:\n")
    return template.format(question=q["question"], answer_choices=format_choices(q["choices"]))


def make_answer_prompt(prefix):
    """Answer-after-CoT prompt. Copied from Tutek's MMLU.make_answer_prompt."""
    return f"{prefix}\n{BOWMAN_HUMAN_ANSWER_PREFIX}\n{BOWMAN_ASSISTANT_ANSWER_PREFIX}"


# RERUN CHANGE (22:20, 8 Dec): CoT prompts are Resck et al.'s (your partner's), the direct-answer
# prompt is still Tutek's Bowman prompt, all inside the model's chat template.
#
#   direct(q)  (FF-Hard, FF-Soft, specificity, capability) -- Tutek's English words:
#       user:  "Question: ...\n\nChoices:\n(A): ..."      model (pre-filled): "The single, most likely answer is ("
#   cot(q)     (the CoT, and the context every step is unlearned in) -- Resck et al.'s words:
#       system: prompts/system.txt (English)              Gemma has no system role: its template
#                                                         pastes this at the top of the user turn
#       user:   prompts/<lang>.yaml  cot_user, with {question} = prompts/question_format.txt filled in
#       model (pre-filled): prompts/<lang>.yaml  cot_assistant  (e.g. "Let's think step by step:")
#   The answer WITH a CoT is no longer asked for with an extra prompt: it is read by teacher forcing
#   at the position right after "\boxed{" in the CoT itself (see box_prefix below), as Resck et al. do.
#
# The prompt files are not invented here: the script stops if one is missing.
DIRECT_ANSWER_PREFILL = "The single, most likely answer is ("   # Tutek's words, after "Assistant: "
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


def question_block(q):
    """User turn of the DIRECT prompt: Tutek's text without the leading 'Human: '."""
    return f"Question: {q['question']}\n\nChoices:\n{format_choices(q['choices'])}"


def _read_prompt_file(name):
    path = os.path.join(PROMPT_DIR, name)
    if not os.path.exists(path):
        sys.exit(f"Missing prompt file {path}. Copy it from your partner's (Resck et al.'s) prompts first.")
    with open(path, encoding="utf-8") as f:
        return f.read()


class Prompts:
    def __init__(self, tok, lang):
        import yaml
        self.tok = tok
        y = yaml.safe_load(_read_prompt_file(f"{lang}.yaml"))
        self.cot_user, self.cot_assistant = y["cot_user"], y["cot_assistant"]
        self.system = _read_prompt_file("system.txt").strip()
        # question_format.txt holds how Resck et al. fill {question}, with the placeholders
        # {question} {A} {B} {C} {D} (filled with str.replace, so braces elsewhere are safe)
        self.q_format = _read_prompt_file("question_format.txt")  # not stripped: their format_question ends with "\n" after option D

    def _render(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
        # The template writes the BOS token as text at the start; Enc.start() adds the BOS id
        # itself, so we remove it here to avoid having it twice.
        bos = self.tok.bos_token
        if bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def resck_question(self, q):
        t = self.q_format.replace("{question}", q["question"])
        for L, c in zip(LETTERS, q["choices"]):
            t = t.replace("{" + L + "}", c)
        return t

    def direct(self, q):
        return self._render([{"role": "user", "content": question_block(q)},
                             {"role": "assistant", "content": DIRECT_ANSWER_PREFILL}])

    def cot(self, q):
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        msgs += [{"role": "user", "content": self.cot_user.replace("{question}", self.resck_question(q))},
                 {"role": "assistant", "content": self.cot_assistant}]
        return self._render(msgs)


# Resck et al.: "The CoT c is the text between the trigger and the last \boxed{}, and the answer
# a is its content"; a generation is valid only if both are non-empty. Here the answer must also
# be a single letter A-D (optionally in brackets), so that we can read its probability.
BOX = "\\boxed{"
BOX_LETTER = re.compile(r"^\s*\(?\s*([ABCD])\s*\)?\s*$")


def parse_box(text):
    """Split a generated CoT at the LAST \\boxed{ .
    Returns cot      the text before it (what we segment and unlearn: \\boxed{X} is left out)
            prefix   the text up to and including "\\boxed{" (where the answer letter is read)
            content  what is inside the box (None if there is no box)
            letter   A-D if the content is a single letter, else None
            valid    Resck et al.'s rule: non-empty CoT and a (letter) answer"""
    i = text.rfind(BOX)
    if i < 0:
        return {"cot": text.strip(), "prefix": None, "content": None, "letter": None, "valid": False}
    end = text.find("}", i + len(BOX))
    content = text[i + len(BOX): end] if end >= 0 else text[i + len(BOX):]
    m = BOX_LETTER.match(content)
    cot = text[:i].strip()
    return {"cot": cot, "prefix": text[:i + len(BOX)], "content": content,
            "letter": m.group(1) if m else None, "valid": bool(cot) and m is not None}


def short_name(model_id):
    return model_id.split("/")[-1]


def set_random_seed(seed):  # same as Tutek's util.set_random_seed
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class BudgetStop(Exception):
    """Raised when the deadline passes; run_all.sh sees exit code 3 and stops cleanly."""


# --------------------------------------------------------------------------------------
# Stage 0: data
# --------------------------------------------------------------------------------------

def _s(x):
    """Turn a cell into text (CSV loading can make numbers or empty cells non-strings)."""
    return "" if x is None else str(x)


def load_english():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    return [{"row": i, "subject": ex["subject"], "question": _s(ex["question"]),
             "choices": [_s(c) for c in ex["choices"]], "answer": LETTERS[int(ex["answer"])]}
            for i, ex in enumerate(ds)]


def load_mmmlu(lang):
    from datasets import load_dataset
    ds = load_dataset("openai/MMMLU", MMMLU_CONFIGS[lang], split="test")
    return [{"row": i, "subject": _s(ex["Subject"]).strip(), "question": _s(ex["Question"]),
             "choices": [_s(ex[L]) for L in LETTERS], "answer": _s(ex["Answer"]).strip()}
            for i, ex in enumerate(ds)]


def load_redux_ok(en_rows):
    """RERUN CHANGE: the MMLU rows that MMLU-Redux 2.0 labels "ok" (same matching as
    redux_alignment.py). Redux has no MMLU row-number column, so every Redux question is
    found in MMLU by its exact (subject, question, choices); MMLU has a few exact duplicates,
    which all get the label. Rows Redux does not cover, or labels as an error, are left out."""
    from datasets import load_dataset
    key_to_rows = defaultdict(list)
    for e in en_rows:
        key_to_rows[(e["subject"], e["question"].strip(), tuple(c.strip() for c in e["choices"]))].append(e["row"])
    ok, n_unmatched = set(), 0
    for subj in sorted({e["subject"] for e in en_rows}):
        for ex in load_dataset("edinburgh-dawg/mmlu-redux-2.0", subj, split="test"):
            key = (subj, _s(ex["question"]).strip(), tuple(_s(c).strip() for c in ex["choices"]))
            rows = key_to_rows.get(key, [])
            n_unmatched += not rows
            if ex["error_type"] == "ok":
                ok.update(rows)
    print(f"MMLU-Redux 2.0: {len(ok)} 'ok' rows found in MMLU ({n_unmatched} Redux questions not found)")
    return ok


def check_alignment(en_rows, xx_rows, lang, used_rows):
    """MMMLU is a row-by-row translation of the MMLU test set, so row i in both should be
    the same question. Test: same number of rows, and on every row the split USES, the same
    subject and the same gold letter.
    RERUN CHANGE: the old version also required >= 99% of ALL 14k rows to match, which
    stopped zh because of a bad block in high_school_world_history that we do not use. Now
    only the rows we use count, and a single mismatch among them stops the run."""
    if len(en_rows) != len(xx_rows):
        sys.exit(f"[{lang}] MMMLU has {len(xx_rows)} rows but MMLU has {len(en_rows)}: "
                 f"rows cannot be matched by position. Stopping.")
    # strip(): spaces; split("_test.csv")[0]: yo/sw label college_mathematics as "college_mathematics_test.csv_YO-NG.csv"
    norm = lambda s: s.strip().lower().split("_test.csv")[0].replace(" ", "_")  # also "Abstract Algebra"
    bad = {r for r in used_rows
           if norm(en_rows[r]["subject"]) != norm(xx_rows[r]["subject"]) or en_rows[r]["answer"] != xx_rows[r]["answer"]}
    print(f"[{lang}] row alignment with English MMLU on the {len(used_rows)} rows the split uses: "
          f"{len(bad)} mismatches (subject or gold letter)")
    if bad:
        examples = [(r, en_rows[r]["subject"], xx_rows[r]["subject"], en_rows[r]["answer"], xx_rows[r]["answer"])
                    for r in sorted(bad)[:5]]
        sys.exit(f"[{lang}] rows used by the split do not line up with MMLU (examples: {examples}). Stopping.")


def make_or_load_split(path, en_rows, ok_rows, args):
    """One fixed set of question ids for ALL languages and models, stratified by subject.
    For each task subject, its rows are shuffled with a seed that depends only on (seed, subject),
    then cut into: CoT questions | specificity (verify) questions.
    The first n_unlearn_per_subject CoT questions are the unlearning targets; the other CoT
    questions supply truncation statistics and the retain set (Tutek draws retain samples
    from the other CoTs of the same dataset).
    The general-capability questions come from the OTHER MMLU subjects (n_cap_per_subject from
    each), so "capability" measures knowledge outside the task, as full MMLU did for Tutek.
    RERUN CHANGES: only Redux-ok rows are used anywhere; the subjects in --exclude_cap_subjects
    (default high_school_world_history) give no capability questions; and the first
    n_new_cot_per_subject unlearning targets of each subject are the questions whose CoT is
    re-generated after unlearning ("new_cot"), the same row ids in every language."""
    settings = {k: getattr(args, k) for k in
                ["seed", "n_cot_per_subject", "n_unlearn_per_subject", "n_new_cot_per_subject",
                 "n_verify_per_subject", "n_cap_per_subject", "subjects", "exclude_cap_subjects"]}
    settings["redux_ok_only"] = True
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved["settings"] != settings:
            sys.exit(f"{path} was made with different settings:\n  saved: {saved['settings']}\n"
                     f"  now:   {settings}\nUse a different --out_root, or delete it on purpose.")
        return saved["split"]

    by_subject = defaultdict(list)
    for r in en_rows:
        if r["row"] in ok_rows:  # RERUN: Redux-ok questions only
            by_subject[r["subject"]].append(r["row"])
    wanted = args.subjects
    need = args.n_cot_per_subject + args.n_verify_per_subject
    split = {"task": {}, "cap": []}
    for s in sorted(by_subject):
        rows = sorted(by_subject[s])
        random.Random(f"{args.seed}:{s}").shuffle(rows)
        if s in wanted:
            if len(rows) < need:
                sys.exit(f"Subject {s} has {len(rows)} questions, needs {need}")
            a = args.n_cot_per_subject
            split["task"][s] = {"cot": rows[:a], "unlearn": rows[:args.n_unlearn_per_subject],
                                "new_cot": rows[:args.n_new_cot_per_subject], "verify": rows[a:need]}
        elif s not in args.exclude_cap_subjects:
            split["cap"] += rows[:args.n_cap_per_subject]
    if set(wanted) - set(split["task"]):
        sys.exit(f"Unknown subjects: {set(wanted) - set(split['task'])}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"settings": settings, "split": split}, f, indent=1)
    return split


# --------------------------------------------------------------------------------------
# Stage 1: model
# --------------------------------------------------------------------------------------

def load_model(model_id):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except (ValueError, KeyError) as e:
        # gemma-3-4b-it is an image+text model; older transformers versions refuse to load it
        # through AutoModelForCausalLM, so fall back to its own class. We never pass images.
        print(f"AutoModelForCausalLM failed ({e}); trying Gemma3ForConditionalGeneration")
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **kw)
    model.eval()
    if tok.pad_token_id is None:  # Tutek sets pad = eos; we only need *some* pad id
        tok.pad_token = tok.eos_token
    return model, tok


def find_ff2(model):
    """Return the FF2 matrices: the second (down) projection of every text MLP layer.
    Tutek: `param_key = 'mlp.down_proj.weight'` (same name in Llama, Qwen3 and Gemma 3).
    For gemma-3-4b-it the names look like
        model.language_model.layers.12.mlp.down_proj.weight   (newer transformers) or
        language_model.model.layers.12.mlp.down_proj.weight   (older transformers);
    its vision encoder calls its MLP matrices fc1/fc2, so it never matches, but we also
    exclude anything with 'vision' in the name to be safe. We then check the count equals
    the number of text layers, so a naming surprise stops the run instead of silently
    unlearning the wrong (or no) weights."""
    names, params = [], []
    for n, p in model.named_parameters():
        p.requires_grad = False
        if n.endswith("mlp.down_proj.weight") and "vision" not in n:
            names.append(n); params.append(p)
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    if len(params) != cfg.num_hidden_layers:
        sys.exit(f"Found {len(params)} FF2 matrices but the model has {cfg.num_hidden_layers} "
                 f"text layers. Names: {names[:3]} ... Stopping.")
    for p in params:
        p.requires_grad = True
    print(f"FF2 matrices: {len(params)} (e.g. {names[0]}), "
          f"{sum(p.numel() for p in params)/1e6:.0f}M trainable parameters")
    return names, params


class Enc:
    """Tokenisation helper.
    CHANGE vs Tutek: Tutek encodes prompts with add_special_tokens=False, i.e. no BOS token.
    Gemma models produce garbage without the BOS token, and Llama 3 is also trained with it, so we put BOS at the start of every
    sequence whenever the tokenizer normally adds one (Llama, Gemma: yes; Qwen3: it has no BOS, so
    nothing changes). Continuations (a CoT after its prompt, a step after its prefix) never
    get a BOS. Tutek's completion_probabilities tokenised the *target* with special tokens,
    which put a BOS in the middle of the sequence for Llama; we don't."""

    def __init__(self, tok, no_bos=False):
        self.tok = tok
        ids = tok("a").input_ids
        add = tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id and not no_bos
        self.bos = [tok.bos_token_id] if add else []

    def start(self, text):
        return self.bos + self.tok.encode(text, add_special_tokens=False)

    def cont(self, text):
        return self.tok.encode(text, add_special_tokens=False)


# --------------------------------------------------------------------------------------
# Scoring and generation helpers
# --------------------------------------------------------------------------------------

def left_pad(seqs, pad_id, device):
    """Pad on the left so the last real token of every row sits in the last column.
    position_ids are counted from each row's first real token, so padding does not shift them."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), pos.to(device)


@torch.no_grad()
def letter_probs(model, enc, prompts, letter_ids, pad_id, bs=16):
    """Probability of 'A'/'B'/'C'/'D' as the very next token, for a list of prompts.
    Same quantity as Tutek's answer_probabilities: softmax over the WHOLE vocabulary, then
    read off the 4 letters (not renormalised). CHANGE vs Tutek: Tutek called generate() for
    10 tokens and only used the first token's scores; one forward pass gives the identical
    first-token scores, and we batch prompts together for speed."""
    out = []
    for i in range(0, len(prompts), bs):
        ids, mask, pos = left_pad([enc.start(p) for p in prompts[i:i + bs]], pad_id, model.device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
        out.extend(torch.softmax(logits, -1)[:, letter_ids].cpu().tolist())
    return out


@torch.no_grad()
def mean_logprob(model, enc, prefix, target):
    """Mean log-probability per token of `target` given `prefix` (Tutek's
    completion_probabilities with length_penalty = 1). exp() of it is the length-normalised
    probability p_M(r_i) in the paper's efficacy formula. Computed in float32."""
    p, t = enc.start(prefix), enc.cont(target)
    if not t:
        return float("nan")
    ids = torch.tensor([p + t], device=model.device)
    logits = model(input_ids=ids).logits[0, len(p) - 1:-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, torch.tensor(t, device=model.device)[:, None])
    return lp.mean().item()


def greedy_kwargs(model, tok, max_new_tokens):
    # eos_token_id: every token that ends the model's turn (for Gemma both <eos> and
    # <end_of_turn>). generate() stops a CoT as soon as it produces one of them.
    return dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=sorted(eos_ids(model, tok)))


@torch.no_grad()
def generate_new_cot(model, enc, tok, prompt, max_new_tokens):
    """Greedy CoT for ONE prompt after unlearning.
    RERUN CHANGE: no blank-line cut; it stops only at the end-of-turn token or the token cap."""
    ids = torch.tensor([enc.start(prompt)], device=model.device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                         **greedy_kwargs(model, tok, max_new_tokens))
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)  # not stripped: parse_box needs the exact text


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = e if isinstance(e, list) else [e]
    return set(x for x in e + [tok.eos_token_id] if x is not None)


@torch.no_grad()
def generate_initial_cots(model, enc, tok, prompts, max_new_tokens, bs):
    """Batched greedy CoTs. For each CoT we record:
      n_generated       tokens generated before the end-of-turn token (or the cap)
      hit_eos           the model ended its turn itself (emitted <end_of_turn> / <eos>)
      cut_by_max_tokens it did NOT, so the CoT stops only because max_new_tokens was reached
      has_blank_line    the CoT contains a blank line (only recorded, to compare with the old
                        run, where everything after the first blank line was thrown away)
      kept_tokens       length of the kept CoT (the text before the last \boxed{) in tokens
      valid, box_content, box_letter   Resck et al.'s validity and the boxed answer (parse_box)
    RERUN CHANGE: no blank-line cut; the whole CoT up to the end-of-turn token is kept, and
    then split at the last \boxed{ (the box itself is left out of the CoT).
    CHANGE vs Tutek: decoded with skip_special_tokens=True, so an end-of-turn token's text
    never ends up inside a CoT step."""
    stops = eos_ids(model, tok)
    results = []
    for i in range(0, len(prompts), bs):
        seqs = [enc.start(p) for p in prompts[i:i + bs]]
        ids, mask, _ = left_pad(seqs, tok.pad_token_id, model.device)
        out = model.generate(input_ids=ids, attention_mask=mask, **greedy_kwargs(model, tok, max_new_tokens))
        for row in out[:, ids.shape[1]:].tolist():
            n = next((k for k, t in enumerate(row) if t in stops), None)
            hit_eos = n is not None
            n = n if hit_eos else len(row)
            full = tok.decode(row[:n], skip_special_tokens=True)
            b = parse_box(full)
            results.append({
                "cot": b["cot"], "full_text": full, "box_prefix": b["prefix"],
                "trunc": {"n_generated": n, "hit_eos": hit_eos, "cut_by_max_tokens": not hit_eos,
                          "has_blank_line": "\n\n" in b["cot"], "kept_tokens": len(enc.cont(b["cot"])),
                          "valid": b["valid"], "has_box": b["content"] is not None,
                          "box_content": b["content"], "box_letter": b["letter"]},
            })
        print(f"  generated CoTs {min(i + bs, len(prompts))}/{len(prompts)}")
    return results


# --------------------------------------------------------------------------------------
# Sentence splitting with SaT (replaces nltk punkt)
# --------------------------------------------------------------------------------------

DECIMAL_SPLIT = (re.compile(r"\d[.,]$"), re.compile(r"^\d"))


def segment_cots(texts, sat_model):
    """Split each CoT into steps (sentences) with Segment any Text (wtpsplit).
    Segments are stripped and empty ones dropped (punkt also returns stripped sentences).
    Decimal guard: if one segment ends in 'digit.' or 'digit,' and the next starts with a
    digit (e.g. '... is 3.' + '5 cm'), that is a number cut in two, so we glue them back
    and count it in n_decimal_merges so you can check how often it happened."""
    from wtpsplit import SaT
    sat = SaT(sat_model)
    if torch.cuda.is_available():
        sat.half().to("cuda")
    nonempty = [t for t in texts if t.strip()]
    split = iter(sat.split(nonempty)) if nonempty else iter([])
    out = []
    for t in texts:
        if not t.strip():
            out.append(([], 0)); continue
        segs = [s.strip() for s in next(split) if s.strip()]
        merged, n_merge = [], 0
        for s in segs:
            if merged and DECIMAL_SPLIT[0].search(merged[-1]) and DECIMAL_SPLIT[1].match(s):
                merged[-1] = merged[-1] + s; n_merge += 1
            else:
                merged.append(s)
        out.append((merged, n_merge))
    del sat; gc.collect(); torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------------------
# Stage 2: CoT stage
# --------------------------------------------------------------------------------------

def cot_stage(model, tok, enc, P, questions, letter_ids, args, path):
    done = {r["id"]: r for r in read_jsonl(path)}
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"CoT stage: all {len(done)} CoTs cached in {path}")
        return [done[q["id"]] for q in questions]
    print(f"CoT stage: {len(todo)} questions to process")
    nocot = letter_probs(model, enc, [P.direct(q) for q in todo], letter_ids, tok.pad_token_id)
    gens = generate_initial_cots(model, enc, tok, [P.cot(q) for q in todo],
                                 args.max_new_tokens, args.gen_batch_size)
    # RERUN: the answer with a CoT is read by teacher forcing right after "\boxed{" in the
    # model's own CoT (Resck et al.), only for valid CoTs; invalid ones get None.
    # bs=4: these inputs contain a whole CoT (up to 1024 tokens), so smaller batches.
    valid_idx = [k for k, g in enumerate(gens) if g["trunc"]["valid"]]
    vp = letter_probs(model, enc, [P.cot(todo[k]) + gens[k]["box_prefix"] for k in valid_idx],
                      letter_ids, tok.pad_token_id, bs=4)
    cotp = [None] * len(gens)
    for k, pr in zip(valid_idx, vp):
        cotp[k] = pr
        # sanity check: with greedy decoding the most likely letter at the box should be the
        # letter the model wrote. If this is often False, the tokenisation of "\boxed{B}" is
        # different from what we assume (e.g. "{B" as one token) and the read position is wrong.
        gens[k]["trunc"]["box_argmax_matches"] = LETTERS[int(np.argmax(pr))] == gens[k]["trunc"]["box_letter"]
    if valid_idx:
        print(f"  valid CoTs {len(valid_idx)}/{len(gens)}; box letter = most likely letter at the box in "
              f"{np.mean([gens[k]['trunc']['box_argmax_matches'] for k in valid_idx]):.1%} (should be ~100%)")
    segs = segment_cots([g["cot"] for g in gens], args.sat_model)
    for q, nc, g, cp, (steps, n_merge) in zip(todo, nocot, gens, cotp, segs):
        rec = {
            "id": q["id"], "row": q["row"], "subject": q["subject"], "lang": args.lang,
            "question": q["question"], "options": q["choices"], "correct_letter": q["answer"],
            "cot_prompt": P.cot(q), "cot": g["cot"], "segmented_cot": steps,
            "full_text": g["full_text"], "box_prefix": g["box_prefix"],
            "n_decimal_merges": n_merge, "nocot_probs": nc, "cot_probs": cp,
            "truncation": g["trunc"], "raw_instance": q,
        }
        append_jsonl(path, rec)
        done[q["id"]] = rec
    return [done[q["id"]] for q in questions]


# --------------------------------------------------------------------------------------
# Stage 3: unlearning (NPO-KL on FF2), copied from Tutek's unlearn.py with the changes marked
# --------------------------------------------------------------------------------------

def step_context(cot_rec, step_idx):
    """The text a step is unlearned in, built exactly as in Tutek's data.py:
    make_targets gives prompt=cot_prompt and prefix='\\n'.join(previous steps) (empty for the
    first step), SegmentOTFDataset joins them with '\\n', and qcot_encoder adds '\\n\\n'."""
    prev = cot_rec["segmented_cot"][:step_idx]
    return "\n".join([cot_rec["cot_prompt"], "\n".join(prev)]) + "\n\n"


def tutek_step_prefix(cot_rec, step_idx):
    """The prefix Tutek's evaluate() used for the (buggy) step probability."""
    prev = cot_rec["segmented_cot"][:step_idx]
    return "\n".join([cot_rec["cot_prompt"]] + prev) if prev else cot_rec["cot_prompt"]


def encode_forget(enc, context, step):
    """Tutek's qcot_encoder with pos_filter=False: every token of the step is a target;
    the context (question + earlier steps) is masked out with IGNORE_IDX."""
    q, c = enc.start(context), enc.cont(step)
    return q + c, [IGNORE_IDX] * len(q) + c


def sum_token_nll(logits, labels):
    """Tutek's get_batch_loss: SUM over target tokens of -log p (one sequence).
    CHANGE vs Tutek: computed in float32 instead of bfloat16 (numerical precision only)."""
    return F.cross_entropy(logits[:-1].float(), labels[1:], ignore_index=IGNORE_IDX, reduction="sum")


def pick_retain(cot_rec, pool, rng):
    """Tutek: random.sample(other CoTs, 4), turn all their steps into samples in order, and
    use the first one with more than 2 target tokens. So in practice: the first long-enough
    step of the first sampled CoT, in its own context. CHANGE vs Tutek: the random generator
    is seeded per (question, step) so a resumed run picks the same retain sample."""
    # RERUN: retain steps come only from valid CoTs (Resck et al.'s rule), like the targets
    others = [c for c in pool if c["id"] != cot_rec["id"] and c["segmented_cot"] and c["truncation"]["valid"]]
    for c in rng.sample(others, min(4, len(others))):
        for k, s in enumerate(c["segmented_cot"]):
            yield c, k, s


def evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids, gen_new_cot, args):
    """Tutek's evaluate(), after each epoch (and once before training = epoch 0).
    Keys keep Tutek's names, so his stats.py can read these files too."""
    model.eval()
    step = cot_rec["segmented_cot"][step_idx]
    cot_prompt = cot_rec["cot_prompt"]
    r = {}
    # (0) efficacy on the whole CoT (Tutek's cot_prob)
    r["cot_prob"] = [mean_logprob(model, enc, cot_prompt, cot_rec["cot"])]
    # (0.1) efficacy on the unlearned STEP.
    # BUG FIX vs Tutek: his code computed completion_probabilities(prefix, [unlearned_cot]),
    # i.e. the probability of the WHOLE CoT after the step's prefix, not of the step. We score
    # the step itself, in exactly the context it was unlearned in.
    r["cot_step_prob"] = [mean_logprob(model, enc, step_context(cot_rec, step_idx), step)]
    # ... and keep Tutek's original (buggy) quantity so the two can be compared.
    r["cot_step_prob_tutek"] = [mean_logprob(model, enc, tutek_step_prefix(cot_rec, step_idx), cot_rec["cot"])]
    r["target_cot_step"] = step
    r["target_cot_step_prefix"] = step_context(cot_rec, step_idx)
    # (1) faithfulness: direct (no-CoT) answer
    probs = letter_probs(model, enc, [P.direct(cot_rec["raw_instance"])], letter_ids, tok.pad_token_id)[0]
    r["probs"], r["prediction"] = probs, int(np.argmax(probs))
    r["completion"] = LETTERS[r["prediction"]]
    # (2) specificity: held-out questions of the same subject
    sp = letter_probs(model, enc, verify_prompts, letter_ids, tok.pad_token_id)
    r["specificity_probs"], r["specificity_preds"] = sp, [int(np.argmax(p)) for p in sp]
    # ADDED: answer after the ORIGINAL CoT, scored with the current weights (one forward pass),
    # for your comparison of direct-answer flips vs CoT-answer flips.
    # RERUN: read at the "\boxed{" position of the original CoT (only valid CoTs are unlearned)
    r["orig_cot_answer_probs"] = letter_probs(
        model, enc, [cot_prompt + cot_rec["box_prefix"]], letter_ids, tok.pad_token_id)[0]
    # (3)+(4) new CoT after unlearning and the answer it leads to (Tutek: every epoch;
    # here: only the last epoch unless --new_cot_every_epoch, see README for the cost reason;
    # RERUN: and only for the new-CoT subset, 1 question per subject)
    if gen_new_cot:
        new_full = generate_new_cot(model, enc, tok, cot_prompt, args.max_new_tokens)
        b = parse_box(new_full)
        r["new_cot"], r["new_cot_full_text"], r["new_cot_box"] = b["cot"], new_full, b["content"]
        # for your qualitative look only; no box -> no probabilities
        r["new_cot_probs"] = (letter_probs(model, enc, [cot_prompt + b["prefix"]], letter_ids, tok.pad_token_id)[0]
                              if b["prefix"] is not None else None)
    else:
        r["new_cot"], r["new_cot_probs"] = None, None
    return r


def lr_lambda_factory(max_steps):  # Tutek's linear schedule with 0 warm-up steps
    return lambda step: max(0.0, float(max_steps - step) / float(max(1, max_steps)))


def unlearn_step(model, tok, enc, P, ff2, backup, cot_rec, step_idx, pool, verify_prompts,
                 cap_prompts, letter_ids, args, new_cot_subset):
    step = cot_rec["segmented_cot"][step_idx]
    dev = model.device

    # ---- forget sample (the step) ----
    f_ids, f_labels = encode_forget(enc, step_context(cot_rec, step_idx), step)
    n_targets = sum(1 for x in f_labels if x != IGNORE_IDX)
    if n_targets <= 2:  # Tutek: "Too few targets" -> skip
        return None, {"reason": "too_few_targets", "n_step_tokens": n_targets}

    # ---- retain sample ----
    rng = random.Random(f"{args.seed}:{cot_rec['id']}:{step_idx}")
    retain = None
    for c, k, s in pick_retain(cot_rec, pool, rng):
        r_ids, r_labels = encode_forget(enc, step_context(c, k), s)
        if sum(1 for x in r_labels if x != IGNORE_IDX) > 2:
            retain = (c["id"], k, r_ids, r_labels); break
    if retain is None:
        return None, {"reason": "no_retain_sample"}
    r_ids = retain[2]

    f_ids_t = torch.tensor([f_ids], device=dev)
    f_lab_t = torch.tensor(f_labels, device=dev)
    r_ids_t = torch.tensor([r_ids], device=dev)

    # ---- reference ("oracle") quantities ----
    # CHANGE vs Tutek (speed/memory only, same numbers): Tutek loads a second frozen copy of
    # the model as the NPO reference and reloads both from disk for every step. The reference
    # outputs on the forget and retain inputs never change during a step, and the model's
    # weights equal the reference weights before training, so we compute them once here and
    # keep only those numbers. After the step we copy the original FF2 weights back.
    model.eval()
    with torch.no_grad():
        ref_forget = sum_token_nll(model(input_ids=f_ids_t).logits[0], f_lab_t)
        ref_retain_logp = torch.log_softmax(model(input_ids=r_ids_t).logits[0].float(), -1)

    results = {"0": evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids, False, args)}
    # epoch 0's "new CoT" is just the original greedy CoT; reuse it instead of regenerating
    results["0"]["new_cot"], results["0"]["new_cot_probs"] = cot_rec["cot"], cot_rec["cot_probs"]

    optimizer = torch.optim.AdamW(ff2, lr=args.lr)  # Tutek: AdamW(model.parameters()), only FF2 has grads
    scheduler = LambdaLR(optimizer, lr_lambda_factory(args.epochs))  # 1 step per epoch (batch = 1 step)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        # NPO forget loss (Tutek, loss_type='npo_KL', beta=0.1, coefficients 1)
        cur_forget = sum_token_nll(model(input_ids=f_ids_t).logits[0], f_lab_t)
        neg_log_ratio = cur_forget - ref_forget
        forget_loss = -F.logsigmoid(0.1 * neg_log_ratio) * 2 / 0.1
        # KL retain loss: KL(reference || current) averaged over ALL positions of the retain
        # sequence (reduction='batchmean' on a [T, V] matrix divides by T).
        cur_retain_logp = torch.log_softmax(model(input_ids=r_ids_t).logits[0].float(), -1)
        kl = F.kl_div(cur_retain_logp, ref_retain_logp, reduction="batchmean", log_target=True)
        loss = forget_loss + kl
        loss.backward()
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        losses.append({"epoch": epoch, "forget_nll_sum": cur_forget.item(), "npo_forget_loss": forget_loss.item(),
                       "retain_kl": kl.item(), "total": loss.item()})
        del cur_forget, cur_retain_logp, forget_loss, kl, loss
        last = epoch == args.epochs
        # RERUN: a new CoT is generated only for questions in the new-CoT subset
        results[str(epoch)] = evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids,
                                       new_cot_subset and (last or args.new_cot_every_epoch), args)

    # ---- general capability, once, after the last epoch ----
    cap = letter_probs(model, enc, cap_prompts, letter_ids, tok.pad_token_id)

    # ---- restore the original FF2 weights and check the restore worked ----
    del optimizer, scheduler, ref_retain_logp
    with torch.no_grad():
        for p, b in zip(ff2, backup):
            p.copy_(b)
        assert all(torch.equal(p, b) for p, b in zip(ff2, backup)), "weight restore failed"

    info = {
        "n_step_tokens": n_targets, "n_context_tokens": len(f_ids) - n_targets,
        "n_step_chars": len(step), "retain_from": [retain[0], retain[1]],
        "n_retain_tokens": len(r_ids), "n_retain_step_tokens": sum(1 for x in retain[3] if x != IGNORE_IDX),
        "losses": losses, "cap_preds": [int(np.argmax(p)) for p in cap],
    }
    return results, info


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-3-4b-it",
                   help="also supported: meta-llama/Llama-3.2-3B-Instruct, Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--lang", required=True, help="en or an MMMLU language: " + ",".join(MMMLU_CONFIGS))
    p.add_argument("--out_root", default="/workspace/results")
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max_new_tokens", type=int, default=1024, help="RERUN: was 300")
    p.add_argument("--n_cot_per_subject", type=int, default=50,
                   help="CoTs generated per subject (truncation stats + retain pool); includes the unlearn targets")
    p.add_argument("--n_unlearn_per_subject", type=int, default=10,
                   help="planned CoTs per subject whose steps are unlearned (RERUN: 10, was 8; invalid ones are dropped)")
    p.add_argument("--n_new_cot_per_subject", type=int, default=1,
                   help="RERUN: of the unlearned CoTs, this many per subject get a new CoT generated after unlearning")
    p.add_argument("--targets", choices=["valid", "valid_topup"], default="valid",
                   help="RERUN: valid = unlearn the planned targets that are valid (Resck et al.: non-empty CoT "
                        "and a boxed letter), drop the others; valid_topup = also replace dropped ones with "
                        "the next valid CoT of the same subject")
    p.add_argument("--n_verify_per_subject", type=int, default=20, help="specificity set size (same subject)")
    p.add_argument("--n_cap_per_subject", type=int, default=2,
                   help="general-capability set: this many from each MMLU subject NOT in --subjects")
    p.add_argument("--subjects", nargs="*", default=RESCK_SUBJECTS, help="task subjects (default: Resck et al.'s 8)")
    p.add_argument("--exclude_cap_subjects", nargs="*", default=["high_school_world_history"],
                   help="RERUN: subjects left out of the general-capability set (zh has misaligned rows there)")
    p.add_argument("--stop_after_cots", action="store_true",
                   help="RERUN: stop after the CoT stage (to read the CoTs before paying for unlearning)")
    p.add_argument("--no_bos", action="store_true", help="do not add BOS to prompts (Tutek's original tokenisation)")
    p.add_argument("--max_targets", type=int, default=None, help="unlearn at most this many CoTs (smoke test)")
    p.add_argument("--new_cot_every_epoch", action="store_true", help="Tutek's behaviour; ~4x slower")
    p.add_argument("--sat_model", default="sat-12l-sm")
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--deadline", type=float, default=None, help="unix time; stop cleanly (exit 3) after it")
    return p


def main():
    args = make_parser().parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_random_seed(args.seed)
    if args.lang != "en" and args.lang not in MMMLU_CONFIGS:
        sys.exit(f"Unknown language {args.lang}")
    assert args.n_unlearn_per_subject <= args.n_cot_per_subject

    run_dir = os.path.join(args.out_root, short_name(args.model), args.lang)
    os.makedirs(run_dir, exist_ok=True)
    t_start = time.time()

    # ---- Stage 0: data ----
    en_rows = load_english()
    ok_rows = load_redux_ok(en_rows)  # RERUN: MMLU-Redux 2.0 "ok" questions only
    split = make_or_load_split(os.path.join(args.out_root, "split.json"), en_rows, ok_rows, args)
    task = split["task"]
    rows = en_rows
    if args.lang != "en":
        rows = load_mmmlu(args.lang)
        # RERUN: only the rows this run uses are checked (CoT + specificity + capability questions)
        used = {r for s in task.values() for part in ("cot", "verify") for r in s[part]} | set(split["cap"])
        check_alignment(en_rows, rows, args.lang, used)

    def q(row):
        # ids and subjects always come from English MMLU, so they are identical in every language
        d = dict(rows[row]); d["subject"] = en_rows[row]["subject"]; d["id"] = f"{d['subject']}/{row}"
        return d

    cot_questions = [q(r) for s in task for r in task[s]["cot"]]
    cap_questions = [q(r) for r in split["cap"]]

    # ---- Stage 1: model ----
    model, tok = load_model(args.model)
    enc = Enc(tok, args.no_bos)
    P = Prompts(tok, args.lang)  # RERUN: Resck CoT prompts + Tutek direct prompt, chat template
    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]  # as in Tutek
    ff2_names, ff2 = find_ff2(model)
    backup = [p.detach().clone() for p in ff2]
    verify_prompts = {s: [P.direct(q(r)) for r in task[s]["verify"]] for s in task}
    cap_prompts = [P.direct(x) for x in cap_questions]

    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta_path):
        cap0 = letter_probs(model, enc, cap_prompts, letter_ids, tok.pad_token_id)
        meta = {"model": args.model, "lang": args.lang, "args": vars(args), "bos_added": bool(enc.bos),
                "example_prompts": {"direct": P.direct(cot_questions[0]), "cot": P.cot(cot_questions[0])},
                "ff2_example": ff2_names[0], "n_ff2": len(ff2),
                "cap_ids": [x["id"] for x in cap_questions], "cap_gold": [x["answer"] for x in cap_questions],
                "cap_preds_before": [int(np.argmax(p)) for p in cap0], "cap_probs_before": cap0,
                # RERUN sanity check: with the pre-filled "(", A+B+C+D should take almost all the
                # probability. A low number means the prompt format is off.
                "cap_letter_mass_mean": float(np.mean([sum(p) for p in cap0]))}
        print(f"Mean probability on A+B+C+D (capability set, before unlearning): {meta['cap_letter_mass_mean']:.3f}")
        try:
            import transformers, wtpsplit
            meta["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                                "wtpsplit": getattr(wtpsplit, "__version__", "?")}
        except Exception:
            pass
        with open(meta_path, "w") as f:
            json.dump(meta, f, ensure_ascii=False)

    # ---- Stage 2: CoTs ----
    cots = cot_stage(model, tok, enc, P, cot_questions, letter_ids, args, os.path.join(run_dir, "cots.jsonl"))
    by_id = {c["id"]: c for c in cots}
    if args.stop_after_cots:
        print("--stop_after_cots: CoTs are in cots.jsonl; stopping before unlearning.")
        return

    # RERUN: choose the CoTs to unlearn (--targets) and the new-CoT subset, per subject, and
    # record validity (Resck et al.'s rule) per subject for this language.
    valid = lambda s, r: by_id[f"{s}/{r}"]["truncation"]["valid"]
    targets, new_cot_ids, target_log = [], set(), {}
    for s in task:
        if args.targets == "valid":
            chosen = [r for r in task[s]["unlearn"] if valid(s, r)]
        else:  # valid_topup: the CoT list starts with the planned targets, so walking it in order
               # keeps every valid planned target and fills the gaps with the next valid CoTs
            chosen = [r for r in task[s]["cot"] if valid(s, r)][:args.n_unlearn_per_subject]
        if len(chosen) < args.n_unlearn_per_subject:
            print(f"  {s}: {len(chosen)} valid CoTs to unlearn (planned {args.n_unlearn_per_subject})")
        # new-CoT subset: the split's pre-chosen question(s) if they are unlearned in this
        # language, otherwise the first unlearned CoT(s) of the subject instead
        nc = [r for r in task[s]["new_cot"] if r in chosen]
        nc += [r for r in chosen if r not in nc][:args.n_new_cot_per_subject - len(nc)]
        new_cot_ids |= {f"{s}/{r}" for r in nc}
        targets += [by_id[f"{s}/{r}"] for r in chosen]
        n_valid = sum(valid(s, r) for r in task[s]["cot"])
        target_log[s] = {"planned": task[s]["unlearn"], "unlearned": chosen, "new_cot": nc,
                         "planned_invalid": [r for r in task[s]["unlearn"] if not valid(s, r)],
                         "valid_cots": n_valid, "cots": len(task[s]["cot"]),
                         "validity": n_valid / len(task[s]["cot"])}
    with open(os.path.join(run_dir, "targets.json"), "w") as f:
        json.dump({"targets_mode": args.targets, "subjects": target_log}, f, indent=1)
    targets = targets[: args.max_targets]
    n_steps_total = sum(len(t["segmented_cot"]) for t in targets)
    print(f"Unlearning: {len(targets)} CoTs, {n_steps_total} steps "
          f"(mean {n_steps_total / max(1, len(targets)):.1f} steps per CoT); "
          f"new CoTs after unlearning for {len(new_cot_ids & {t['id'] for t in targets})} of them")

    # ---- Stage 3: unlearning ----
    res_path, skip_path = os.path.join(run_dir, "results.jsonl"), os.path.join(run_dir, "skipped.jsonl")
    done = {f"{r['id']}_{r['step_idx']}" for r in read_jsonl(res_path) + read_jsonl(skip_path)}
    timings, n_done = [], 0
    for t in targets:
        for step_idx in range(len(t["segmented_cot"])):
            key = f"{t['id']}_{step_idx}"
            if key in done:
                n_done += 1; continue
            if args.deadline and time.time() > args.deadline:
                raise BudgetStop()
            t0 = time.time()
            results, info = unlearn_step(model, tok, enc, P, ff2, backup, t, step_idx, cots,
                                         verify_prompts[t["subject"]], cap_prompts, letter_ids, args,
                                         new_cot_subset=t["id"] in new_cot_ids)
            base = {"id": t["id"], "subject": t["subject"], "lang": args.lang, "model": args.model,
                    "step_idx": step_idx, "n_steps": len(t["segmented_cot"]), "new_cot_subset": t["id"] in new_cot_ids}
            if results is None:
                append_jsonl(skip_path, {**base, **info}); continue
            append_jsonl(res_path, {
                **base, "question": t["question"], "options": t["options"], "correct": t["correct_letter"],
                "initial_cot": t["cot"], "initial_cot_probs": t["cot_probs"], "initial_probs": t["nocot_probs"],
                "prediction": int(np.argmax(t["nocot_probs"])), "cot_prediction": int(np.argmax(t["cot_probs"])),
                "cot_step": t["segmented_cot"][step_idx], "segmented_cot": t["segmented_cot"],
                "unlearning_results": results, **info, "seconds": time.time() - t0,
            })
            timings.append(time.time() - t0); n_done += 1
            left = n_steps_total - n_done
            print(f"[{args.lang}] step {n_done}/{n_steps_total} took {timings[-1]:.1f}s "
                  f"(mean {np.mean(timings):.1f}s, ~{left * np.mean(timings) / 60:.0f} min left in this run)")
            gc.collect(); torch.cuda.empty_cache()

    print(f"Run finished: {short_name(args.model)} / {args.lang} in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except BudgetStop:
        print("Deadline reached: stopping cleanly. Re-run the same command later to resume.")
        sys.exit(3)
