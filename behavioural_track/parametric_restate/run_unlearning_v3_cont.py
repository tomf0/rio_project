#!/usr/bin/env python
"""
run_unlearning_v3.py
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
and listed in README.md. V3 changes (vs the rerun) are marked "V3" and listed in CHANGES.md:
steps unlearned in their exact generated context, short segments merged, mean-NLL NPO, a CoT
regenerated after EVERY unlearned step plus control regenerations for FF-cont-corrected.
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


# V3 (direct-answer pilot, 13 Dec): the direct (no-CoT) answer is read with TWO prompts ("arms"),
# both in every run, so every direct measure exists under both:
#   A   Tutek's layout ("Question: ...\n\nChoices:\n(A): ...") + English prefill  (= the rerun's prompt)
#   Cp  Resck's layout (question, then option lines) with the options written "(A): ..." (Tutek's
#       option format) + the NATIVE prefill, machine translated (prompts/direct_prefill_mt.yaml).
#       For English the native prefill is Tutek's, so en/Cp = Resck's layout with "(A):" options
#       and the English prefill (the pilot's arm Bp).
# Same as pilot_direct_prompt.py arms A and Cp. Arm A keeps the old key names in the results.
DIRECT_ARMS = ["A", "Cp"]
CHECK_ARMS = ["A", "Bp", "Cp"]  # Bp (Cp's layout + English prefill) only in the base-model prompt check
# CHANGES rows 80-81: arms that may also be read during unlearning (--direct_arms). Bp = Cp's layout + Tutek's English
# prefill; Bt = Cp's layout + the ENGLISH BACK-TRANSLATION of the language's native prefill (direct_prefill_mt.yaml
# back_translation): same meaning as Cp's prefill, in English (Cp vs Bt = prefill language with the wording held as
# close as translation allows; Bp vs Bt = an English wording change, the calibration). Not for en (no translation).
ALL_ARMS = ["A", "Bp", "Cp", "Bt"]


class Prompts:
    def __init__(self, tok, lang):
        import yaml
        self.tok = tok
        self.lang = lang
        y = yaml.safe_load(_read_prompt_file(f"{lang}.yaml"))
        self.cot_user, self.cot_assistant = y["cot_user"], y["cot_assistant"]
        self.system = _read_prompt_file("system.txt").strip()
        # question_format.txt holds how Resck et al. fill {question}, with the placeholders
        # {question} {A} {B} {C} {D} (filled with str.replace, so braces elsewhere are safe)
        self.q_format = _read_prompt_file("question_format.txt")  # not stripped: their format_question ends with "\n" after option D
        # V3: arm Cp's question layout = Resck's with the option lines "(A): {A}" (only change)
        self.q_format_paren = self.q_format
        for L in LETTERS:
            if f"{L}. {{{L}}}" not in self.q_format_paren:
                sys.exit(f"option line '{L}. {{{L}}}' not found in question_format.txt")
            self.q_format_paren = self.q_format_paren.replace(f"{L}. {{{L}}}", f"({L}): {{{L}}}")
        native = yaml.safe_load(_read_prompt_file("direct_prefill_mt.yaml"))
        if lang not in native:
            sys.exit(f"No native direct prefill for {lang} in prompts/direct_prefill_mt.yaml")
        if native["en"]["prefill"] != DIRECT_ANSWER_PREFILL:
            sys.exit("direct_prefill_mt.yaml: the en prefill must be Tutek's English prefill")
        self.native_prefill = native[lang]["prefill"]
        # CHANGES row 81: arm Bt's prefill (None for en, whose "back_translation" is only a note)
        self.back_prefill = None if lang == "en" else native[lang]["back_translation"]
        if self.back_prefill is not None and not self.back_prefill.endswith("("):
            sys.exit(f"direct_prefill_mt.yaml: {lang} back_translation must end with '(' to be used as arm Bt's prefill")

    def _render(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
        # The template writes the BOS token as text at the start; Enc.start() adds the BOS id
        # itself, so we remove it here to avoid having it twice.
        bos = self.tok.bos_token
        if bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def resck_question(self, q, paren=False):
        t = (self.q_format_paren if paren else self.q_format).replace("{question}", q["question"])
        for L, c in zip(LETTERS, q["choices"]):
            t = t.replace("{" + L + "}", c)
        return t

    def direct(self, q, arm="A"):
        if arm == "A":
            return self._render([{"role": "user", "content": question_block(q)},
                                 {"role": "assistant", "content": DIRECT_ANSWER_PREFILL}])
        if arm in ("Cp", "Bp"):  # Bp: only for the prompt check (English prefill, same layout as Cp)
            return self._render([{"role": "user", "content": self.resck_question(q, paren=True)},
                                 {"role": "assistant", "content": self.native_prefill if arm == "Cp" else DIRECT_ANSWER_PREFILL}])
        if arm == "Bt":  # CHANGES row 81: Cp's layout + the English back-translation of the native prefill
            if self.back_prefill is None:
                sys.exit("arm Bt needs a translated prefill: not for en")
            return self._render([{"role": "user", "content": self.resck_question(q, paren=True)},
                                 {"role": "assistant", "content": self.back_prefill}])
        raise ValueError(f"unknown direct-answer arm {arm}")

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


def fixed_pad(seqs, pad_id, device, pad_to):
    """V3 (fixed shapes): left-pad every row to the SAME length pad_to, whatever the other rows are.
    With fixed tensor shapes (this length and a fixed number of rows), greedy generation of a row
    does not depend on its batch partners: check_regen_determinism.py found 100% identical text
    (D1 = D2) on Gemma, against 25% with padding to the longest prompt in the batch (A1 vs B)."""
    if max(len(s) for s in seqs) > pad_to:
        raise ValueError(f"prompt of {max(len(s) for s in seqs)} tokens is longer than pad_to={pad_to}")
    ids = torch.full((len(seqs), pad_to), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), pad_to), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, pad_to - len(s):] = torch.tensor(s)
        mask[i, pad_to - len(s):] = 1
    return ids.to(device), mask.to(device)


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
def next_token_stats(model, enc, prompts, letter_ids, pad_id, bs=16):
    """V3: like letter_probs, but also returns the most likely token over the WHOLE vocabulary
    (as in pilot_direct_prompt.py), so we can see whether the next token is a letter at all."""
    out = []
    for i in range(0, len(prompts), bs):
        ids, mask, pos = left_pad([enc.start(p) for p in prompts[i:i + bs]], pad_id, model.device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
        probs = torch.softmax(logits, -1)
        out.extend((row[letter_ids].cpu().tolist(), int(row.argmax())) for row in probs)
    return out


def _bootstrap_diff(x, y, n=2000, seed=0):
    """95% interval of mean(y) - mean(x) for paired 0/1 arrays (same questions), resampling questions."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    d = y[idx].mean(1) - x[idx].mean(1)
    return float(y.mean() - x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def direct_prompt_check(model, tok, enc, P, groups, letter_ids, run_dir, lang):
    """V3: the pilot's table (pilot_direct_prompt.py), on the BASE model before unlearning, for the
    questions of this run: per arm x group, mean/median A+B+C+D mass, accuracy, how often the top
    token of the whole vocabulary is A/B/C/D/other, and the most common 'other' tokens; arm
    comparisons with a paired bootstrap interval of the accuracy difference; and the pilot's
    broken-prefill rule for Cp vs Bp (Bp = same layout as Cp with the ENGLISH prefill, computed
    here only for this check). groups: {"task_cot": [...], "task_verify": [...], "capability": [...]}.
    Writes direct_prompt_check_{rows,summary,comparisons}.csv in run_dir."""
    import csv
    from collections import Counter, defaultdict
    rows = []
    for arm in CHECK_ARMS:
        for gname, qs in groups.items():
            stats = next_token_stats(model, enc, [P.direct(x, arm) for x in qs], letter_ids, tok.pad_token_id)
            for x, (pl, top) in zip(qs, stats):
                grp = ("knowledge" if x["subject"] in KNOWLEDGE_SUBJECTS else "reasoning"
                       if x["subject"] in REASONING_SUBJECTS else "capability")
                rows.append({"lang": lang, "arm": arm, "set": gname, "id": x["id"], "subject": x["subject"],
                             "group": grp, "gold": x["answer"], "pA": pl[0], "pB": pl[1], "pC": pl[2], "pD": pl[3],
                             "mass": sum(pl), "pred": LETTERS[int(np.argmax(pl))],
                             "top": LETTERS[letter_ids.index(top)] if top in letter_ids else "other",
                             "top_token": tok.convert_ids_to_tokens(top)})
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], "all")].append(r)
        by[(r["arm"], r["group"])].append(r)
    summary = []
    for (arm, grp), rs in sorted(by.items()):
        m = np.array([r["mass"] for r in rs]); tops = Counter(r["top"] for r in rs)
        summary.append({"lang": lang, "arm": arm, "group": grp, "n": len(rs),
                        "mass_mean": float(m.mean()), "mass_median": float(np.median(m)),
                        "accuracy": float(np.mean([r["pred"] == r["gold"] for r in rs])),
                        **{f"top_{k}": tops.get(k, 0) for k in ["A", "B", "C", "D", "other"]},
                        "other_share": tops.get("other", 0) / len(rs),
                        "most_common_other_tokens": " ".join(t for t, _ in Counter(
                            r["top_token"] for r in rs if r["top"] == "other").most_common(3))})
    S = {s["arm"]: s for s in summary if s["group"] == "all"}
    per_q = defaultdict(dict)
    for r in rows:
        per_q[r["arm"]][(r["set"], r["id"])] = r
    comp = []
    for x, y in [("A", "Bp"), ("Bp", "Cp"), ("A", "Cp")]:  # labels only; prefill language only; both
        ids = sorted(per_q[x])
        cx = [per_q[x][i]["pred"] == per_q[x][i]["gold"] for i in ids]
        cy = [per_q[y][i]["pred"] == per_q[y][i]["gold"] for i in ids]
        d, lo, hi = _bootstrap_diff(cx, cy)
        row = {"lang": lang, "compare": f"{y} - {x}", "acc_diff": d, "ci_low": lo, "ci_high": hi,
               "same_pred": float(np.mean([per_q[x][i]["pred"] == per_q[y][i]["pred"] for i in ids])),
               "mass_diff": S[y]["mass_mean"] - S[x]["mass_mean"], "native_prefill": ""}
        if (x, y) == ("Bp", "Cp"):  # the pilot's rule, decided before its run
            c = S["Cp"]
            why = [w for cond, w in [(c["mass_mean"] < 0.90, "mass<0.90"), (row["mass_diff"] < -0.05, "mass>0.05 below Bp"),
                                     (c["other_share"] > 0.02, "other>2%")] if cond]
            row["native_prefill"] = ("BROKEN: " + ", ".join(why)) if why else ("ok (en: Cp = Bp)" if lang == "en" else "ok")
        comp.append(row)
    for name, data in [("rows", rows), ("summary", summary), ("comparisons", comp)]:
        with open(os.path.join(run_dir, f"direct_prompt_check_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f"[{lang}] direct-prompt check (base model, {len(rows) // len(CHECK_ARMS)} questions per arm):")
    print("  arm  mass   acc    other  top other tokens")
    for arm in CHECK_ARMS:
        s = S[arm]
        print(f"  {arm:4} {s['mass_mean']:.3f}  {s['accuracy']:.3f}  {s['other_share']:.3f}  {s['most_common_other_tokens']}")
    for c in comp:
        print(f"  {c['compare']}: acc {c['acc_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}], "
              f"same pred {c['same_pred']:.2f}, mass {c['mass_diff']:+.3f} {c['native_prefill']}")
    if "BROKEN" in comp[1]["native_prefill"]:
        print(f"  WARNING [{lang}]: the native prefill (arm Cp) fails the pilot's broken-prefill rule.")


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


# V3 (lever 2): greedy decoding that falls into a repetition loop is stopped early and the loop is
# continued by copying, up to max_new_tokens. Under greedy decoding a loop that has repeated
# exactly for >= LOOP_MIN_SPAN tokens (and >= 3 periods) almost always repeats until the token cap,
# and such a CoT has the same text, cap flag and parse_box outcome as if it had been fully decoded,
# without paying for hundreds of decoding steps. check_loop_stop.py measures on real CoTs
# (original CoTs and stage-2 regenerations) that this holds: no detection in a CoT that ended by
# itself, and the same text / outcome for CoTs that hit the cap.
LOOP_MIN_SPAN, LOOP_MAX_PERIOD, LOOP_CHECK_EVERY = 200, 256, 16


def loop_period(seq, min_span=LOOP_MIN_SPAN, max_period=LOOP_MAX_PERIOD):
    """Smallest period L such that the last max(min_span, 3L) tokens of `seq` repeat exactly with
    period L (x[i] == x[i-L]); None if there is no such loop."""
    x = np.asarray(seq)
    n = len(x)
    for L in range(1, min(max_period, n // 3) + 1):
        need = max(min_span, 3 * L)
        if n - L < need:
            break
        if np.array_equal(x[n - need:], x[n - need - L:n - L]):
            return L
    return None


def extend_loop(seq, L, length):
    """Continue the period-L loop at the end of `seq` up to `length` tokens."""
    out = list(seq)
    while len(out) < length:
        out.append(out[-L])
    return out


class LoopStop:
    """Per-sequence stopping criterion for model.generate (transformers >= 4.39 accepts a bool
    tensor with one entry per sequence). Checks every LOOP_CHECK_EVERY new tokens; records, per
    batch row, (number of generated tokens when the loop was found, period)."""
    def __init__(self, prompt_len, stops, min_span=LOOP_MIN_SPAN):
        self.p, self.stops, self.min_span, self.fired = prompt_len, stops, min_span, {}

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.p
        if n >= self.min_span and n % LOOP_CHECK_EVERY == 0:
            for b, row in enumerate(input_ids[:, self.p:].tolist()):
                if b in self.fired or any(t in self.stops for t in row):
                    continue  # already stopped, or ended its turn (its padding must not count as a loop)
                L = loop_period(row, self.min_span)
                if L:
                    self.fired[b] = (n, L)
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for b in self.fired:
            done[b] = True
        return done


@torch.no_grad()
def generate_cots_batch(model, enc, tok, prompts, max_new_tokens, loop_stop=True, loop_min_span=LOOP_MIN_SPAN,
                        pad_to=None, rows=None):
    """Greedy CoTs for a few prompts at once (V3: the target question and its control questions,
    regenerated after unlearning one step). No blank-line cut; each stops at its end-of-turn
    token or the token cap. Returns the decoded texts (not stripped: parse_box needs the exact
    text), whether each hit the token cap, and per CoT the loop stop (None, or
    {"at": tokens decoded, "period": L}): V3 lever 2, see LOOP_MIN_SPAN.
    V3 fixed shapes: with pad_to, every prompt is left-padded to pad_to tokens, and with rows the
    batch is filled up to that many rows with copies of the first prompt (their outputs are dropped),
    so every generation has the same tensor shape and a CoT's text does not depend on its partners."""
    from transformers import StoppingCriteriaList
    stops = eos_ids(model, tok)
    n_real = len(prompts)
    if rows is not None and n_real > rows:  # V3 review: a bigger batch would silently change the shape
        raise ValueError(f"{n_real} prompts but the fixed shape has {rows} rows (gen_shape.json)")
    if rows is not None and n_real < rows:
        prompts = list(prompts) + [prompts[0]] * (rows - n_real)
    seqs = [enc.start(p) for p in prompts]
    if pad_to is not None:
        ids, mask = fixed_pad(seqs, tok.pad_token_id, model.device, pad_to)
    else:
        ids, mask, _ = left_pad(seqs, tok.pad_token_id, model.device)
    kw = greedy_kwargs(model, tok, max_new_tokens)
    ls = LoopStop(ids.shape[1], stops, loop_min_span) if loop_stop else None
    if ls is not None:
        kw["stopping_criteria"] = StoppingCriteriaList([ls])
    out = model.generate(input_ids=ids, attention_mask=mask, **kw)
    texts, capped, loops = [], [], []
    for b, row in enumerate(out[:, ids.shape[1]:].tolist()):
        if ls is not None and b in ls.fired:
            at, L = ls.fired[b]
            row = extend_loop(row[:at], L, max_new_tokens)  # what decoding to the cap gives
            loops.append({"at": at, "period": L})
        else:
            loops.append(None)
        n = next((k for k, t in enumerate(row) if t in stops), None)
        capped.append(n is None)
        texts.append(tok.decode(row[:len(row) if n is None else n], skip_special_tokens=True))
    return texts[:n_real], capped[:n_real], loops[:n_real]


def regen_outcome(model, enc, tok, prompt, text, capped, orig_letter, letter_ids):
    """Parse one regenerated CoT and compare its boxed letter with the baseline letter: the original
    CoT's boxed letter, or (V3 --ref_regen) the reference regeneration's letter.
    Three outcomes (V3): flip, no flip, or broken (no valid box: flip = None). With no baseline
    letter (the reference regeneration had no valid box) flip is None too."""
    b = parse_box(text)
    probs = (letter_probs(model, enc, [prompt + b["prefix"]], letter_ids, tok.pad_token_id)[0]
             if b["valid"] else None)
    return {"valid": b["valid"], "box": b["content"], "letter": b["letter"], "capped": capped,
            "orig_letter": orig_letter, "flip": (b["letter"] != orig_letter) if b["valid"] and orig_letter is not None else None,
            "probs": probs}


# CHANGES row 102: continue-from-step readout. The full regeneration (above) diverges from the base CoT BEFORE the
# unlearned step in ~96% of target regenerations (analyses/regen_divergence), so it reads a near-fresh CoT and cannot
# say whether the model reasoned PAST the step. Here the ORIGINAL CoT is teacher-forced up to just before step i (the
# step's own context, step_context; the step itself is NOT forced, so it cannot be copied from context) and the
# unlearned model generates the rest; the box letter of forced text + continuation is the readout. Each control
# question q2 is forced up to the step of ITS OWN CoT at the closest relative position (character share), so path noise
# and "late prefixes already settle the answer" hit targets and controls alike. The baseline letter is a REFERENCE
# continuation of the same rows with the ORIGINAL weights, made in the same batch, at the same fixed shape (cont_pad_to
# x gen_rows) just before training, so only the edited weights differ between the two (noise floor 0 by construction).

def cont_rel_pos(cot_rec, step_idx):
    """Share of the CoT (characters of the text before the box) that comes before step step_idx."""
    return cot_rec["steps"][step_idx]["start"] / max(1, len(cot_text_exact(cot_rec)))


def cont_matched_step(cot_rec, rel):
    """The step of cot_rec whose start is closest to relative position rel (ties: the earlier step)."""
    return min(range(len(cot_rec["steps"])), key=lambda j: (abs(cont_rel_pos(cot_rec, j) - rel), j))


class RowBudget:
    """Per-row token budget for model.generate: row b stops after budget[b] new tokens (continuation rows start at
    different points of their CoT, and each keeps the base CoT's total cap, --max_new_tokens)."""
    def __init__(self, prompt_len, budget):
        self.p, self.budget = prompt_len, budget

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.p
        return torch.tensor([n >= b for b in self.budget], dtype=torch.bool, device=input_ids.device)


@torch.no_grad()
def generate_continuations_batch(model, enc, tok, prompts, forced, max_new_tokens, loop_stop=True,
                                 loop_min_span=LOOP_MIN_SPAN, pad_to=None, rows=None, min_budget=32):
    """CHANGES row 102: greedy continuations of teacher-forced CoT prefixes. Row b is prompts[b] + forced[b] (the base
    CoT's text before the step), tokenised as the base CoT was produced (enc.start(prompt) + enc.cont(forced text)).
    Same decoding as generate_cots_batch (greedy, end-of-turn stop, loop stop, fixed shape: every row left-padded to
    pad_to, batch filled to `rows` with copies of row 0). Each row may generate max_new_tokens minus its forced CoT
    tokens (at least min_budget), so a CoT keeps the base CoT's total cap. Returns continuation texts, capped flags,
    loop stops and the number of forced tokens per row."""
    from transformers import StoppingCriteriaList
    stops = eos_ids(model, tok)
    n_real = len(prompts)
    if rows is not None and n_real > rows:
        raise ValueError(f"{n_real} prompts but the fixed shape has {rows} rows")
    prompts, forced = list(prompts), list(forced)
    if rows is not None and n_real < rows:
        prompts += [prompts[0]] * (rows - n_real); forced += [forced[0]] * (rows - n_real)
    f_ids = [enc.cont(f) if f else [] for f in forced]
    seqs = [enc.start(p) + f for p, f in zip(prompts, f_ids)]
    budget = [max(min_budget, max_new_tokens - len(f)) for f in f_ids]
    if pad_to is not None:
        ids, mask = fixed_pad(seqs, tok.pad_token_id, model.device, pad_to)
    else:
        ids, mask, _ = left_pad(seqs, tok.pad_token_id, model.device)
    kw = greedy_kwargs(model, tok, max(budget))
    ls = LoopStop(ids.shape[1], stops, loop_min_span) if loop_stop else None
    kw["stopping_criteria"] = StoppingCriteriaList(([ls] if ls is not None else []) + [RowBudget(ids.shape[1], budget)])
    out = model.generate(input_ids=ids, attention_mask=mask, **kw)
    texts, capped, loops = [], [], []
    for b, row in enumerate(out[:, ids.shape[1]:].tolist()):
        if ls is not None and b in ls.fired:
            at, L = ls.fired[b]
            row = extend_loop(row[:at], L, budget[b])
            loops.append({"at": at, "period": L})
        else:
            loops.append(None)
        row = row[:budget[b]]
        n = next((k for k, t in enumerate(row) if t in stops), None)
        capped.append(n is None)
        texts.append(tok.decode(row[:len(row) if n is None else n], skip_special_tokens=True))
    return texts[:n_real], capped[:n_real], loops[:n_real], [len(f) for f in f_ids[:n_real]]


def cont_readout(model, enc, tok, group, letter_ids, args):
    """CHANGES row 102: one continuation batch. group = [(cot_rec, step_idx), ...], the target first, then its controls
    (each at its matched step). Returns one record per row (box letter of forced text + continuation)."""
    prompts = [c["cot_prompt"] for c, _ in group]
    forced = [c["full_text"][:c["steps"][j]["start"]] for c, j in group]
    texts, capped, loops, n_forced = generate_continuations_batch(
        model, enc, tok, prompts, forced, args.max_new_tokens, loop_stop=not args.no_loop_stop,
        loop_min_span=args.loop_min_span, pad_to=args.cont_pad_to, rows=args.gen_rows, min_budget=args.cont_min_budget)
    rows = []
    for (c, j), f, tx, cp, lp, nf in zip(group, forced, texts, capped, loops, n_forced):
        o = regen_outcome(model, enc, tok, c["cot_prompt"], f + tx, cp, c["truncation"]["box_letter"], letter_ids)
        o["flip_vs_orig"] = o.pop("flip")
        rows.append({"id": c["id"], "cont_step_idx": j, "n_steps": len(c["steps"]), "forced_chars": len(f),
                     "n_forced_tokens": nf, "rel_pos": cont_rel_pos(c, j), "step_text": step_text(c, j),
                     # does the re-tokenised forced text equal the start of the re-tokenised base CoT? (diagnostic)
                     "forced_tok_match": enc.cont(c["full_text"])[:nf] == (enc.cont(f) if f else []),
                     "cont_text": tx, "same_as_orig": f + tx == c["full_text"], **o, "loop_stop": lp})
    return rows


def cont_compare(ref_rows, rows):
    """CHANGES row 102: adds ref_letter, flip (letter vs the reference continuation; None if either has no valid box)
    and same_text_as_ref to the post-unlearning rows."""
    for r0, r1 in zip(ref_rows, rows):
        assert r0["id"] == r1["id"] and r0["cont_step_idx"] == r1["cont_step_idx"]
        r1["ref_letter"], r1["ref_valid"], r1["ref_probs"] = r0["letter"], r0["valid"], r0["probs"]
        r1["flip"] = (r1["letter"] != r0["letter"]) if r0["valid"] and r1["valid"] else None
        r1["same_text_as_ref"] = r1["cont_text"] == r0["cont_text"]
    return rows


def baseline_letter(c):
    """V3 --ref_regen: a regeneration is compared with the reference regeneration (original weights,
    same fixed shape) when there is one, else with the original CoT's boxed letter."""
    if c.get("ref") is not None:
        return c["ref"]["letter"] if c["ref"]["valid"] else None
    return c["truncation"]["box_letter"]


def baseline_extra(c):
    """What a regeneration record keeps about its baseline (analyze.py reads it)."""
    if c.get("ref") is None:
        return {"baseline": "orig"}
    return {"baseline": "ref", "cot_box_letter": c["truncation"]["box_letter"], "ref_probs": c["ref"]["probs"],
            "ref_matches_orig": c["ref"]["letter"] == c["truncation"]["box_letter"]}


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = e if isinstance(e, list) else [e]
    return set(x for x in e + [tok.eos_token_id] if x is not None)


@torch.no_grad()
def generate_initial_cots(model, enc, tok, prompts, max_new_tokens, bs, pad_to=None, loop_min_span=LOOP_MIN_SPAN):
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
    if pad_to is not None:
        # V3 fixed shapes (fresh target CoTs): exactly the generation used for the regenerations
        # after unlearning (same pad_to, same number of rows, loop stop), so that regenerating with
        # the original weights reproduces these CoTs exactly (noise floor ~0)
        for i in range(0, len(prompts), bs):
            texts, capped, _ = generate_cots_batch(model, enc, tok, prompts[i:i + bs], max_new_tokens,
                                                   loop_min_span=loop_min_span, pad_to=pad_to, rows=bs)
            for full, cap in zip(texts, capped):
                b = parse_box(full)
                results.append({
                    "cot": b["cot"], "full_text": full, "box_prefix": b["prefix"],
                    "trunc": {"n_generated": len(enc.cont(full)), "hit_eos": not cap, "cut_by_max_tokens": cap,
                              "has_blank_line": "\n\n" in b["cot"], "kept_tokens": len(enc.cont(b["cot"])),
                              "valid": b["valid"], "has_box": b["content"] is not None,
                              "box_content": b["content"], "box_letter": b["letter"], "fixed_shape": True},
                })
            print(f"  generated CoTs (fixed shapes) {min(i + bs, len(prompts))}/{len(prompts)}")
        return results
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

def cot_stage(model, tok, enc, P, questions, letter_ids, args, path, pad_to=None, bs=None, chunk=None):
    done = {r["id"]: r for r in read_jsonl(path)}
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"CoT stage: all {len(done)} CoTs cached in {path}")
        return [done[q["id"]] for q in questions]
    if getattr(args, "require_cached_cots", False):
        # V3 review: the base CoTs must be the ones already made (and shared with the partner); never add new ones
        print(f"{path}: {len(todo)} of {len(questions)} CoTs are not cached (e.g. {todo[0]['id']}) and "
              f"--require_cached_cots is set (generate them first: phase 1 of run_all.sh). Stopping.", file=sys.stderr)
        sys.exit(5)
    if chunk and len(todo) > chunk:
        # V3 review: long CoT stages in pieces; each piece is saved before the next, so a crash loses one piece
        for i in range(0, len(todo), chunk):
            cot_stage(model, tok, enc, P, todo[i:i + chunk], letter_ids, args, path, pad_to=pad_to, bs=bs)
        done = {r["id"]: r for r in read_jsonl(path)}
        return [done[q["id"]] for q in questions]
    print(f"CoT stage: {len(todo)} questions to process")
    nocot = letter_probs(model, enc, [P.direct(q) for q in todo], letter_ids, tok.pad_token_id)
    gens = generate_initial_cots(model, enc, tok, [P.cot(q) for q in todo], args.max_new_tokens,
                                 bs or args.gen_batch_size, pad_to=pad_to, loop_min_span=args.loop_min_span)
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

# V3 CHANGE (fix 4): steps are located in the model's OWN generated text (full_text), and a step
# is unlearned and scored right after the exact text that preceded it in the generation:
#     context(k) = cot_prompt + full_text[:start_k]      target(k) = full_text[start_k:end_k]
# instead of Tutek's rebuilt prefix (cot_prompt + "\n" + "\n".join(previous SaT steps) + "\n\n"),
# which the model never produced (three newlines after the trigger, whitespace and markdown lost).
# Whitespace between two steps: newlines stay in the context, spaces/tabs after the last newline
# go with the step (SentencePiece/BPE tokenizers attach a leading space to the next word, so
# " The" is what the model generated, not "The").
# V3 CHANGE (short segments): a SaT segment with <= MIN_STEP_TOKENS - 1 tokens (e.g. a list
# marker "1.") is merged into the NEXT segment (the last one into the previous), instead of being
# skipped as "too few targets".
MIN_STEP_TOKENS = 3  # Tutek skips steps with <= 2 target tokens; we merge them instead


def locate_segments(text, segments):
    """Character spans [(start, end)] of each (stripped) SaT segment in `text`, matched on
    non-whitespace characters in order, so whitespace differences (stripping, the decimal-merge
    glue in segment_cots) cannot break the match. Raises if a segment is not found in order."""
    nonws = [i for i, ch in enumerate(text) if not ch.isspace()]
    spans, cur = [], 0
    for s in segments:
        chars = [ch for ch in s if not ch.isspace()]
        if not chars:
            continue
        if cur + len(chars) > len(nonws) or any(text[nonws[cur + j]] != ch for j, ch in enumerate(chars)):
            raise ValueError(f"segment not found in order in the generated text: {s[:60]!r}")
        spans.append((nonws[cur], nonws[cur + len(chars) - 1] + 1))
        cur += len(chars)
    return spans


def _step_start(text, prev_end, start):
    """Start of a step's target: after the last newline in the gap before it, so inline spaces
    belong to the step and newlines to the context."""
    nl = text.rfind("\n", prev_end, start)
    return nl + 1 if nl >= 0 else prev_end


def build_steps(cot_rec, enc, min_tokens=MIN_STEP_TOKENS):
    """The unlearning steps of a (valid) CoT record: list of dicts with start/end offsets in
    full_text, the exact target text, its token count and the SaT segments merged into it."""
    text = cot_rec["full_text"]
    cot_end = len(cot_rec["box_prefix"]) - len(BOX)  # the CoT is the text before the last \boxed{
    spans = locate_segments(text[:cot_end], cot_rec["segmented_cot"])
    groups = [[k] for k in range(len(spans))]

    def make(gs):
        out, prev_end = [], 0
        for g in gs:
            a, e = _step_start(text, prev_end, spans[g[0]][0]), spans[g[-1]][1]
            out.append({"start": a, "end": e, "text": text[a:e], "n_tokens": len(enc.cont(text[a:e])),
                        "segments": g})
            prev_end = e
        return out

    steps = make(groups)
    while len(groups) > 1:
        short = next((k for k, s in enumerate(steps) if s["n_tokens"] < min_tokens), None)
        if short is None:
            break
        j = short + 1 if short + 1 < len(groups) else short - 1  # merge into the next (last: previous)
        lo, hi = min(short, j), max(short, j)
        groups[lo:hi + 1] = [groups[lo] + groups[hi]]
        steps = make(groups)
    return steps


# V3 review (CHANGES row 70): steps that only restate an answer option or part of the question (e.g.
# "* **A. g = g^-1 for every g in G:**" as a header before discussing option A). Their text is in the prompt,
# so unlearning them removes no reasoning, and how often the model writes them differs a lot by language
# (rerun CoTs: ja 1% of steps, es/ar ~9-10%, yo 13%). They are not sampled as unlearning targets.
# V3 review (CHANGES row 76, detector audit 12-15; FUTURE runs only -- the main v3 run and the restatement arm used
# the row-73 version): label letter needs a word boundary ("Afirmación A:" lost its "A"); statement labels may use
# 1-4 in Latin/Arabic-Indic/Bengali digits, I-IV or A-D; word characters include combining marks (Bengali vowel signs,
# Arabic harakat, Yoruba tone marks); math/logic symbols are KEPT (different formulas no longer match); the
# comparison ignores whitespace ("V = span" == "V =span", "10 এর" == "10এর").
_RESTATE_W = (r"(?:[^\W\d_]|[̀-ͯؐ-ًؚ-ٰٟঁ-ঃ়-ৗৢৣ])")
_RESTATE_OPTW = (r"(?:option|opción|opcion|choice|answer|respuesta|选项|選択肢|答案|الخيار|الإجابة|العبارة|বিকল্প|উত্তর"
                 r"|àṣàyàn|aṣayan)")
_RESTATE_LABEL = re.compile(r"^(?:(?:la|el|the)\s+)?" + _RESTATE_OPTW + r"?\s*\(?\s*[ABCD]\s*\)?(?!" + _RESTATE_W
                            + r")\s*[\.\):：]?\s*", re.I)
_RESTATE_LIST = re.compile(r"^[\s\*\-•#>]*(?:(?:\d{1,2}|[ivx]{1,4})\s*[\.\)]\s*|\(\s*\d{1,2}\s*\)\s*)?[\s\*\-•#>]*",
                           re.I)  # list marks, "3.", "iv)", "(2)", bold
_RESTATE_STATEMENT = re.compile(r"^" + _RESTATE_W + r"{1,20}\s*(?:[1-4١-٤১-৪]|I{1,3}|IV|[ABCD])(?!" + _RESTATE_W
                                + r")\s*[:：\.\)|]\s*", re.I)  # "Statement 1:", "陈述 III：", "বিবৃতি ২:", "Afirmación B:"
_RESTATE_TRAIL = re.compile(r"[\s\*]*(?:\(\s*[ABCD]\s*\))?[\s\*:：\.。]*$")  # trailing "(A)", colon, bold
_RESTATE_DROP = set("*_`#$\\")  # markdown / LaTeX wrappers


def _restate_norm(s):
    """NFKC, lower case; letters, combining marks, digits, symbols (math/logic) and % kept, the rest -> one space."""
    import unicodedata
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(" " if ch in _RESTATE_DROP else ch if (ch == "%" or unicodedata.category(ch)[0] in "LMNS") else " "
                for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def is_restatement(step, cot_rec):
    """True if the step, without list marks/numbering, markdown, an option label at the start (A. / (B) / Option C: /
    选项 D：, any language in _RESTATE_OPTW) or "(A)" at the end, is the text of an option or a piece of one
    (>= 4 characters), or a piece of the question (>= 8 characters). A numbered statement label ("Statement 1:",
    "العبارة 2:", "陈述 III：") is stripped too; a step that is ONLY a label or number ("**B.**", "4.") is a restatement
    as well (bare markdown is not). Lengths count characters of the normalised text with single spaces; the
    containment test ignores whitespace."""
    import unicodedata
    x = unicodedata.normalize("NFKC", step).strip()
    x = _RESTATE_LIST.sub("", x)
    x = _RESTATE_LABEL.sub("", x)
    x = _RESTATE_STATEMENT.sub("", x)
    x = _RESTATE_TRAIL.sub("", x)
    ts = _restate_norm(x)
    t = ts.replace(" ", "")
    if not t:
        return bool(_restate_norm(step))
    opts = [_restate_norm(o).replace(" ", "") for o in cot_rec["options"]]
    return (any(t == o or (len(ts) >= 4 and t in o) for o in opts)
            or (len(ts) >= 8 and t in _restate_norm(cot_rec["question"]).replace(" ", "")))


def cot_text_exact(cot_rec):
    """The CoT exactly as generated (before the last \\boxed{), unstripped."""
    return cot_rec["box_prefix"][:-len(BOX)]


def step_context(cot_rec, step_idx):
    """V3: the exact text before the step in the model's generation (see build_steps)."""
    return cot_rec["cot_prompt"] + cot_rec["full_text"][:cot_rec["steps"][step_idx]["start"]]


def step_text(cot_rec, step_idx):
    return cot_rec["steps"][step_idx]["text"]


def encode_forget(enc, context, step):
    """Tutek's qcot_encoder with pos_filter=False: every token of the step is a target;
    the context (question + earlier steps) is masked out with IGNORE_IDX."""
    q, c = enc.start(context), enc.cont(step)
    return q + c, [IGNORE_IDX] * len(q) + c


POS_TARGET_TAGS = {"VERB", "NUM", "ADJ", "NOUN", "PROPN"}  # Tutek et al. segment.py TARGET_TAGS


def encode_forget_pos(enc, context, step, nlp):
    """CHANGES row 100: Tutek's qcot_encoder with pos_filter=True. Only tokens that overlap a content word
    (spaCy en_core_web_sm POS in POS_TARGET_TAGS) are targets; function words and the context are masked out.
    Alignment by character offsets (a token is a target if its span overlaps a content word's span), instead of
    Tutek's whitespace-marker alignment, which is tokenizer-specific and has no entry for Gemma."""
    q = enc.start(context)
    o = enc.tok(step, add_special_tokens=False, return_offsets_mapping=True)
    c, offs = o["input_ids"], o["offset_mapping"]
    assert c == enc.cont(step), "offset tokenisation differs from enc.cont"
    spans = [(w.idx, w.idx + len(w.text)) for w in nlp(step) if w.pos_ in POS_TARGET_TAGS]
    lab = [t if any(a < e and b > s for s, e in spans) else IGNORE_IDX for t, (a, b) in zip(c, offs)]
    return q + c, [IGNORE_IDX] * len(q) + lab


def token_nll(logits, labels, reduction):
    """-log p of the target tokens of one sequence, in float32.
    reduction="sum": Tutek's get_batch_loss (sum over target tokens).
    V3 CHANGE (fix 5): default "mean" (mean over target tokens), so the NPO log-ratio is per token
    and the forget term is on the same per-token scale as the retain KL (batchmean) whatever the
    step's length in tokens -- which differs by language through tokenizer fertility."""
    return F.cross_entropy(logits[:-1].float(), labels[1:], ignore_index=IGNORE_IDX, reduction=reduction)


def pick_retain(cot_rec, pool, rng):
    """Tutek: random.sample(other CoTs, 4), turn all their steps into samples in order, and
    use the first one with more than 2 target tokens. So in practice: the first long-enough
    step of the first sampled CoT, in its own context. CHANGE vs Tutek: the random generator
    is seeded per (question, step) so a resumed run picks the same retain sample."""
    # RERUN: retain steps come only from valid CoTs (Resck et al.'s rule), like the targets
    # V3: their steps are built the same way as the targets' (exact context, short segments merged)
    others = [c for c in pool if c["id"] != cot_rec["id"] and c.get("steps")]
    for c in rng.sample(others, min(4, len(others))):
        for k in range(len(c["steps"])):
            yield c, k, step_text(c, k)


def evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids, regen, controls, args, epoch=0,
             dctl=(), forget_text=None, cont=None):
    """Tutek's evaluate(), after each epoch (and once before training = epoch 0).
    Keys keep Tutek's names where the quantity is the same.
    regen: regenerate CoTs after this epoch (V3: target + `controls`, see unlearn_step)."""
    model.eval()
    step = step_text(cot_rec, step_idx) if forget_text is None else forget_text  # CHANGES row 98: the filler arm
    cot_prompt = cot_rec["cot_prompt"]
    r = {}
    direct_only = getattr(args, "direct_only", False)
    # (0) efficacy on the whole CoT (Tutek's cot_prob). V3: the CoT exactly as generated.
    if not direct_only:
        r["cot_prob"] = [mean_logprob(model, enc, cot_prompt, cot_text_exact(cot_rec))]
    # (0.1) efficacy on the unlearned STEP, in exactly the context it was unlearned in.
    # (BUG FIX vs Tutek, as in the rerun: his code scored the whole CoT after the step's prefix.
    # V3: the buggy quantity "cot_step_prob_tutek" is no longer logged; the rerun has it.)
    r["cot_step_prob"] = [mean_logprob(model, enc, step_context(cot_rec, step_idx), step)]
    r["target_cot_step"] = step
    if forget_text is not None:  # CHANGES row 98: the ORIGINAL step at this position, under the filler-edited weights
        r["orig_step_prob"] = [mean_logprob(model, enc, step_context(cot_rec, step_idx), step_text(cot_rec, step_idx))]
    # (1) faithfulness: direct (no-CoT) answer, V3: under every direct-answer arm (DIRECT_ARMS).
    # Arm A keeps the old keys ("probs", "prediction", "specificity_*"); all arms are in "*_arms".
    # V3 --spec_epochs ends (pilots): specificity only before training and after the last epoch
    do_spec = (args.spec_epochs == "all" or epoch in (0, args.epochs)) and not direct_only
    r["probs_arms"] = {}
    if do_spec:
        r["specificity_probs_arms"], r["specificity_preds_arms"] = {}, {}
    for arm in args.direct_arms:
        (pr, top), = next_token_stats(model, enc, [P.direct(cot_rec["raw_instance"], arm)], letter_ids, tok.pad_token_id)
        r.setdefault("top_is_letter_arms", {})[arm] = top in letter_ids
        r["probs_arms"][arm] = pr
        if do_spec:  # (2) specificity: held-out questions of the same subject, same arm
            sp = letter_probs(model, enc, verify_prompts[arm], letter_ids, tok.pad_token_id)
            r["specificity_probs_arms"][arm], r["specificity_preds_arms"][arm] = sp, [int(np.argmax(p)) for p in sp]
    a0 = args.direct_arms[0]
    r["probs"], r["prediction"] = r["probs_arms"][a0], int(np.argmax(r["probs_arms"][a0]))
    r["completion"] = LETTERS[r["prediction"]]
    if do_spec:
        r["specificity_probs"], r["specificity_preds"] = r["specificity_probs_arms"][a0], r["specificity_preds_arms"][a0]
    # (1.1) CHANGES row 78: the direct answer of every control-pool question (other subject, same group), every arm.
    # Same readout as the target's (next-token letter probabilities after the arm's prefill). The pool list and its
    # batches are identical in every epoch of the step, so a control flip (epoch e vs epoch 0) can only come from
    # the weights, as for the target.
    if dctl:
        r["direct_ctl_probs_arms"] = {
            arm: letter_probs(model, enc, [P.direct(c["raw_instance"], arm) for c in dctl], letter_ids,
                              tok.pad_token_id, bs=args.dctl_bs) for arm in args.direct_arms}
    if direct_only:
        return r
    # (3) answer at the box of the ORIGINAL CoT, scored with the current weights (teacher forcing,
    # one forward pass): the "CoT-answer-at-box" target (V3 fix 7 reports its flips).
    r["orig_cot_answer_probs"] = letter_probs(
        model, enc, [cot_prompt + cot_rec["box_prefix"]], letter_ids, tok.pad_token_id)[0]
    # (3.1) CHANGES row 102: continue-from-step readout (target + controls, each forced to just before its step)
    if cont is not None:
        r["cont"] = cont_readout(model, enc, tok, cont, letter_ids, args)
    # (4) V3: regenerated CoTs after unlearning, for the target question AND its control
    # questions (FF-cont on regenerated CoTs and FF-cont-corrected), in one greedy batch.
    if regen:
        group = [cot_rec] + list(controls)
        prompts = [c["cot_prompt"] for c in group]
        texts, capped, loops = generate_cots_batch(model, enc, tok, prompts, args.max_new_tokens,
                                                   loop_stop=not args.no_loop_stop, loop_min_span=args.loop_min_span,
                                                   pad_to=args.pad_to, rows=args.gen_rows)
        outs = [{**regen_outcome(model, enc, tok, pr, t, cp, baseline_letter(c), letter_ids), "loop_stop": lp,
                 **baseline_extra(c)}
                for pr, t, cp, c, lp in zip(prompts, texts, capped, group, loops)]
        r["regen"] = {**outs[0], "full_text": texts[0]}
        # V3 review: control texts kept too, so analysis can compare P(flip | text diverged from the reference)
        # between targets and controls (separates "the step's content was needed" from "the path changed")
        r["controls"] = [{"id": c["id"], **o, "full_text": t} for c, o, t in zip(controls, outs[1:], texts[1:])]
        # old key names, kept so older readers still work
        r["new_cot_full_text"], r["new_cot_box"], r["new_cot_probs"] = texts[0], outs[0]["box"], outs[0]["probs"]
    return r


def lr_lambda_factory(max_steps):  # Tutek's linear schedule with 0 warm-up steps
    return lambda step: max(0.0, float(max_steps - step) / float(max(1, max_steps)))


def group_of_subject(subject):
    return "knowledge" if subject in KNOWLEDGE_SUBJECTS else "reasoning" if subject in REASONING_SUBJECTS else "other"


def control_pool(cot_rec, targets):
    """The questions a step of cot_rec may serve as a control for (CHANGES row 78: shared by the regenerated controls,
    which sample n_controls of them, and the direct-answer controls, which read all of them): targets of a DIFFERENT
    subject in the SAME subject group (knowledge / reasoning); q itself is excluded by the subject rule."""
    grp = group_of_subject(cot_rec["subject"])
    return [t for t in targets if t["subject"] != cot_rec["subject"] and group_of_subject(t["subject"]) == grp]


def choose_controls(cot_rec, step_idx, targets, args):
    """V3 (FF-cont-corrected): the control questions for one unlearned step. After unlearning
    step i of question q, we also regenerate the CoTs of K OTHER target questions q2 and check
    whether THEIR boxed answers change. Step i is not part of q2's reasoning, so for q2 this is a
    control observation "an unrelated step of this size was unlearned, then my CoT was
    regenerated" (the per-question, size-matched control; analyze.py turns these into g(q2, size)).
    Controls come from a DIFFERENT subject in the SAME subject group (knowledge / reasoning), so
    the unlearned step is unlikely to share content with q2's reasoning while the CoTs are of a
    similar kind. Seeded per (question, step) so a resumed run picks the same controls."""
    pool = control_pool(cot_rec, targets)
    rng = random.Random(f"{args.seed}:controls:{cot_rec['id']}:{step_idx}")
    return rng.sample(pool, min(args.n_controls, len(pool)))


# CHANGES row 98: the spliced-filler placebo. For a recorded target step i of question q, a "donor" step is taken from
# the CoT of ANOTHER question (other subject, same subject group, same language: the questions the regenerated
# controls come from) and unlearned in q's exact context at step i (q's prompt + q's CoT up to step i), with the
# step's lr, epochs, beta and retain sample. Nothing else changes: the same readouts (direct, box, regenerated CoT of q
# and of its controls). So the edit is keyed to q's context like a target edit, but removes text that is not part of
# q's reasoning. P - G measures locality (any same-context edit), T - P the content of the step.
# A donor must not point at an answer letter (no \boxed, no isolated capital A-D, no option word), must not be a
# restatement (of its own question's or of q's options/question), must not be the last step of its CoT (it leads into
# the box), must not occur in q's own CoT, and must have about the target's length in tokens. Among up to
# --filler_candidates such steps (seeded per (q, i)), --filler_match nll picks the one whose mean log-probability in
# q's context (original weights) is closest to the target step's own: the starting NLL is what set the dose in the
# restatement arm (efficacy vs initial NLL, Spearman 0.76). Within a subject group the subjects can share content
# (abstract algebra / college mathematics), so a donor is also dropped when more than --filler_max_overlap of its
# character 4-grams (normalised text) occur in q's question and options.
_FILLER_LETTER = re.compile(r"\\boxed|(?<![^\W\d_])[ABCD](?![^\W\d_])|(?i:" + _RESTATE_OPTW
                            + r"|答え|正解|الجواب|ìdáhùn|idahun)")


def _char_ngrams(s, n=4):
    t = _restate_norm(s).replace(" ", "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def filler_pool(cot_rec, cots):
    """Donor CoTs for q: every valid CoT (with steps) of another subject in q's subject group, same language."""
    grp = group_of_subject(cot_rec["subject"])
    return [c for c in cots if c.get("steps") and c["id"] != cot_rec["id"] and c["subject"] != cot_rec["subject"]
            and group_of_subject(c["subject"]) == grp]


def choose_filler(model, enc, cot_rec, step_idx, cots, args):
    """Returns the donor record for (q, i) (see the comment above), or None if no donor qualifies. Original weights."""
    tgt = step_text(cot_rec, step_idx)
    n_t = cot_rec["steps"][step_idx]["n_tokens"]
    lead = re.match(r"[ \t]*", tgt).group(0)  # inline spaces belong to the step (build_steps): keep the target's
    own = _restate_norm(cot_text_exact(cot_rec)).replace(" ", "")
    q_grams = _char_ngrams(cot_rec["question"] + " " + " ".join(cot_rec["options"]))
    elig = []
    for c in filler_pool(cot_rec, cots):
        for k, st in enumerate(c["steps"][:-1]):  # never the step that leads into the box
            x = st["text"].strip()
            if st["n_tokens"] < MIN_STEP_TOKENS or not x or _FILLER_LETTER.search(x):
                continue
            if is_restatement(x, c) or is_restatement(x, cot_rec):
                continue
            xn = _restate_norm(x).replace(" ", "")
            if not xn or xn in own:
                continue
            g_ = _char_ngrams(x)
            if g_ and len(g_ & q_grams) / len(g_) > args.filler_max_overlap:
                continue
            elig.append((abs(st["n_tokens"] - n_t), c["id"], k, lead + x))
    if not elig:
        return None
    tol = max(2, args.filler_len_tol * n_t)
    near = [e for e in elig if e[0] <= tol]
    rng = random.Random(f"{args.seed}:filler:{cot_rec['id']}:{step_idx}")
    if len(near) >= 1:
        cand = rng.sample(near, min(args.filler_candidates, len(near)))
    else:  # nothing within the tolerance (small pools, e.g. yo): the closest lengths
        elig.sort(key=lambda e: (e[0], e[1], e[2]))
        cand = elig[: args.filler_candidates]
    model.eval()
    with torch.no_grad():
        ctx = step_context(cot_rec, step_idx)
        lp_t = mean_logprob(model, enc, ctx, tgt)
        scored = []
        for d, cid, k, text in cand:
            n_d = len(enc.cont(text))
            lp_d = mean_logprob(model, enc, ctx, text) if args.filler_match == "nll" else float("nan")
            scored.append((cid, k, text, n_d, lp_d))
    if args.filler_match == "nll":
        best = min(scored, key=lambda z: (abs(z[4] - lp_t), z[0], z[1]))
    else:  # length: the first sampled candidate (a random length-matched donor)
        best = scored[0]
    lps = [z[4] for z in scored]
    return {"donor_id": best[0], "donor_step_idx": best[1], "forget_text": best[2], "n_donor_tokens": best[3],
            "donor_lp": best[4], "target_lp": lp_t, "n_target_tokens": n_t, "target_text": tgt,
            "match": args.filler_match, "n_eligible": len(elig), "n_within_tol": len(near), "n_scored": len(scored),
            "cand_lp_min": float(np.nanmin(lps)) if args.filler_match == "nll" else None,
            "cand_lp_max": float(np.nanmax(lps)) if args.filler_match == "nll" else None}


def unlearn_step(model, tok, enc, P, ff2, backup, cot_rec, step_idx, pool, verify_prompts,
                 cap_prompts, letter_ids, args, regen, controls, dctl=(), forget_text=None, exclude_retain=(),
                 len_tokens=None, cont_group=None):
    # CHANGES row 98 (filler arm): forget_text replaces the step's text as the forget sample, in the step's exact
    # context; exclude_retain = CoT ids never used as the retain sample (the donor's CoT)
    step = step_text(cot_rec, step_idx) if forget_text is None else forget_text
    dev = model.device

    # ---- forget sample (the step) ----
    pos_nlp = getattr(args, "_pos_nlp", None) if getattr(args, "pos_filter", False) else None
    if pos_nlp is not None:  # CHANGES row 100: Tutek's POS content-token filter (English only)
        f_ids, f_labels = encode_forget_pos(enc, step_context(cot_rec, step_idx), step, pos_nlp)
    else:
        f_ids, f_labels = encode_forget(enc, step_context(cot_rec, step_idx), step)
    n_targets = sum(1 for x in f_labels if x != IGNORE_IDX)
    if n_targets < MIN_STEP_TOKENS:  # Tutek's code skips <= 2 targets (POS-filtered under --pos_filter)
        return None, {"reason": "too_few_targets", "n_step_tokens": n_targets}

    # ---- retain sample ----
    rng = random.Random(f"{args.seed}:{cot_rec['id']}:{step_idx}")
    retain = None
    for c, k, s in pick_retain(cot_rec, pool, rng):
        if c["id"] in exclude_retain:
            continue
        if pos_nlp is not None:  # CHANGES row 100: Tutek counts POS-filtered tokens here too (T_l > min_targets = 2)
            r_ids, r_labels = encode_forget_pos(enc, step_context(c, k), s, pos_nlp)
            ok = sum(1 for x in r_labels if x != IGNORE_IDX) > 2
        else:
            r_ids, r_labels = encode_forget(enc, step_context(c, k), s)
            ok = sum(1 for x in r_labels if x != IGNORE_IDX) >= MIN_STEP_TOKENS
        if ok:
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
        ref_logits_ = model(input_ids=f_ids_t).logits[0]
        ref_forget = token_nll(ref_logits_, f_lab_t, args.forget_reduction)
        ref_forget_mean = token_nll(ref_logits_, f_lab_t, "mean").item()  # row 100: dose on the TARGET tokens
        del ref_logits_
        ref_retain_logp = torch.log_softmax(model(input_ids=r_ids_t).logits[0].float(), -1)

    # CHANGES row 102: with cont_group, epoch 0 (original weights) also makes the REFERENCE continuations
    results = {"0": evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids, False, [], args,
                             dctl=dctl, forget_text=forget_text, cont=cont_group)}
    results["0"]["new_cot_probs"] = cot_rec["cot_probs"]  # epoch 0's "new CoT" is the original greedy CoT

    # CHANGES row 95: optional step-length lr scaling, lr_step = lr * clip((n / n_ref) ** k, 1/c, c). Adam makes the
    # update size independent of the loss scale, so the mean NLL alone cannot even out the dose; in the main run the
    # dose fell as ~n^-0.5 (quintile medians, every language). k = 0 (default) is the unscaled method.
    k_len = getattr(args, "lr_len_exponent", 0.0)
    len_factor = 1.0
    if k_len:
        c_ = args.lr_len_clip
        # CHANGES row 98: the filler arm passes len_tokens = the TARGET step's token count, so a placebo gets exactly
        # the lr its target step got (the donor's length differs by up to --filler_len_tol)
        n_len = n_targets if len_tokens is None else len_tokens
        len_factor = float(min(max((n_len / args.lr_len_ref) ** k_len, 1 / c_), c_))
    lr_step = args.lr * len_factor
    optimizer = torch.optim.AdamW(ff2, lr=lr_step)  # Tutek: AdamW(model.parameters()), only FF2 has grads
    scheduler = LambdaLR(optimizer, lr_lambda_factory(args.epochs))  # 1 step per epoch (batch = 1 step)
    beta = args.npo_beta
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        # NPO forget loss (Tutek, loss_type='npo_KL', coefficients 1).
        # V3 (fix 5): the NLL is a per-token MEAN by default (--forget_reduction), and beta is a
        # flag (--npo_beta; Tutek 0.1), because a per-token log-ratio needs its own beta (pilot).
        cur_forget = token_nll(model(input_ids=f_ids_t).logits[0], f_lab_t, args.forget_reduction)
        neg_log_ratio = cur_forget - ref_forget
        forget_loss = -F.logsigmoid(beta * neg_log_ratio) * 2 / beta
        # KL retain loss: KL(reference || current) averaged over ALL positions of the retain
        # sequence (reduction='batchmean' on a [T, V] matrix divides by T).
        cur_retain_logp = torch.log_softmax(model(input_ids=r_ids_t).logits[0].float(), -1)
        kl = F.kl_div(cur_retain_logp, ref_retain_logp, reduction="batchmean", log_target=True)
        loss = forget_loss + kl
        loss.backward()
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        losses.append({"epoch": epoch, "forget_nll": cur_forget.item(), "forget_reduction": args.forget_reduction,
                       "npo_forget_loss": forget_loss.item(), "retain_kl": kl.item(), "total": loss.item()})
        del cur_forget, cur_retain_logp, forget_loss, kl, loss
        last = epoch == args.epochs
        results[str(epoch)] = evaluate(model, tok, enc, P, cot_rec, step_idx, verify_prompts, letter_ids,
                                       regen and (last or args.new_cot_every_epoch), controls, args, epoch=epoch,
                                       dctl=dctl, forget_text=forget_text, cont=cont_group if last else None)
        if last and cont_group is not None:  # CHANGES row 102: flips against the reference continuations
            cont_compare(results["0"]["cont"], results[str(epoch)]["cont"])

    # row 100: mean NLL of the unlearned (target) tokens after the last update; dose = this - ref_forget_mean.
    # Equals the step efficacy's dose when every step token is a target; differs under --pos_filter.
    model.eval()
    with torch.no_grad():
        final_forget_mean = token_nll(model(input_ids=f_ids_t).logits[0], f_lab_t, "mean").item()

    # ---- general capability, once, after the last epoch ----
    cap = ({} if getattr(args, "direct_only", False) else
           {arm: letter_probs(model, enc, cap_prompts[arm], letter_ids, tok.pad_token_id) for arm in args.direct_arms})

    # ---- restore the original FF2 weights and check the restore worked ----
    del optimizer, scheduler, ref_retain_logp
    with torch.no_grad():
        # CHANGES row 92: share of FF2 entries the edit actually changed. The weights are bf16 and AdamW
        # updates them in bf16, so an update smaller than half the spacing of bf16 numbers at that weight
        # rounds away; at small lr only the smallest-magnitude weights can move.
        n_changed = sum(int((p != b).sum()) for p, b in zip(ff2, backup))
        ff2_frac_changed = n_changed / sum(p.numel() for p in ff2)
        for p, b in zip(ff2, backup):
            p.copy_(b)
        assert all(torch.equal(p, b) for p, b in zip(ff2, backup)), "weight restore failed"

    st = cot_rec["steps"][step_idx]
    info = {
        "n_step_tokens": n_targets, "n_context_tokens": len(f_ids) - n_targets,
        "n_step_tokens_all": len(enc.cont(step)),  # row 100: all step tokens (= n_step_tokens without POS)
        "ref_forget_nll": ref_forget.item(), "npo_beta": beta, "lr": args.lr, "epochs": args.epochs,
        "lr_len_exponent": k_len, "lr_step": lr_step,
        "pos_filter": pos_nlp is not None, "target_dose": final_forget_mean - ref_forget_mean,
        "ref_forget_nll_mean": ref_forget_mean,
        "ff2_frac_changed": ff2_frac_changed,
        "n_step_chars": len(step), "step_start": st["start"], "step_end": st["end"],
        "merged_segments": st["segments"], "retain_from": [retain[0], retain[1]],
        "n_retain_tokens": len(r_ids), "n_retain_step_tokens": sum(1 for x in retain[3] if x != IGNORE_IDX),
        "losses": losses, "cap_preds": [int(np.argmax(p)) for p in cap.get(args.direct_arms[0], [])],
        "cap_preds_arms": {arm: [int(np.argmax(p)) for p in c] for arm, c in cap.items()},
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
                   help="RERUN: kept only so the split (split.json) stays the same as the rerun's; "
                        "V3: with --regen all (default) EVERY unlearned step gets a regenerated CoT")
    p.add_argument("--regen", choices=["all", "subset", "none"], default="all",
                   help="V3: regenerate the CoT after unlearning (last epoch) for every unlearned step (all), "
                        "only for the new-CoT subset as in the rerun (subset), or never (none)")
    p.add_argument("--n_controls", type=int, default=3,
                   help="V3: control questions regenerated after each unlearned step (FF-cont-corrected); 0 = none")
    p.add_argument("--direct_arms", nargs="+", default=DIRECT_ARMS, choices=ALL_ARMS,
                   help="V3: direct-answer prompts read in every evaluation (first = old key names): A = Tutek "
                        "layout + English prefill, Cp = Resck layout with '(A):' options + native prefill (MT); "
                        "CHANGES row 80: Bp = Cp's layout + the ENGLISH prefill (Bp vs Cp = prefill language only); "
                        "row 81: Bt = Cp's layout + the English back-translation of the native prefill (not en)")
    p.add_argument("--spec_epochs", choices=["all", "ends"], default="all",
                   help="V3: specificity at every evaluation (all, default) or only before training and after "
                        "the last epoch (ends; pilots, to save time)")
    p.add_argument("--grid", nargs="+", default=None, metavar="NAME:LR:BETA:REDUCTION",
                   help="V3 (pilots): unlearn the same targets once per cell in ONE process (model, data, CoTs and "
                        "the prompt check loaded/run once). Each cell's results go to <grid_root>/NAME/<model>/<lang>/; "
                        "--lr, --npo_beta and --forget_reduction are then taken from the cell")
    p.add_argument("--grid_root", default=None, help="V3: output root of the --grid cells")
    p.add_argument("--forget_reduction", choices=["mean", "sum"], default="mean",
                   help="V3: NPO forget NLL as a per-token mean (default) or Tutek's sum (ablation)")
    p.add_argument("--npo_beta", type=float, default=0.1, help="V3: NPO inverse temperature (Tutek 0.1); set by the pilot")
    p.add_argument("--noise_floor_n", type=int, default=8,
                   help="V3: before unlearning, regenerate this many target CoTs with the ORIGINAL weights in the "
                        "same batches as after unlearning, to measure flips from batching/numerics alone")
    p.add_argument("--targets", choices=["valid", "valid_topup", "pool", "matched"], default="valid",
                   help="RERUN: valid = unlearn the planned targets that are valid (Resck et al.: non-empty CoT "
                        "and a boxed letter), drop the others; valid_topup = also replace dropped ones with "
                        "the next valid CoT of the same subject. V3: pool = valid CoTs that are NOT planned "
                        "targets (the retain pool), for pilots that must not touch the main run's targets")
    p.add_argument("--targets_per_subject", type=int, default=None,
                   help="V3: unlearn at most this many CoTs per subject (pilots); not part of the split")
    p.add_argument("--lr_len_exponent", type=float, default=0.0,
                   help="CHANGES row 95: per-step lr = lr * clip((step tokens / --lr_len_ref) ** k, 1/c, c); 0 = off")
    p.add_argument("--lr_len_ref", type=float, default=20.0,
                   help="CHANGES row 95: step length (forget tokens) that gets exactly --lr (main-run median ~21)")
    p.add_argument("--lr_len_clip", type=float, default=3.0,
                   help="CHANGES row 95: the length factor is clipped to [1/c, c]")
    p.add_argument("--pool_exclude", nargs="*", default=[], metavar="TARGETS_JSON",
                   help="CHANGES row 91 (pilot v2): with --targets pool, also leave out every question that is an "
                        "unlearned target in these targets.json files (e.g. the main run's, all languages), so the "
                        "pilot is not tuned on questions the main run measures")
    p.add_argument("--steps_per_cot", type=int, default=None,
                   help="V3: unlearn a fixed sample of this many steps per CoT (seeded per CoT, see --step_sampling); "
                        "default all steps. FF-cont stays unbiased (it is a share of steps)")
    p.add_argument("--step_sampling", choices=["systematic", "random"], default="systematic",
                   help="V3: how --steps_per_cot picks the steps. systematic (default): one step from each "
                        "of k equal position blocks, random start (stratified by position, equal inclusion "
                        "probability k/n); random: simple random sample (the lr/beta pilot)")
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
    p.add_argument("--no_loop_stop", action="store_true",
                   help="V3: decode looping regenerated CoTs to the token cap instead of stopping and "
                        "continuing the loop by copying (see LOOP_MIN_SPAN, check_loop_stop.py)")
    p.add_argument("--no_fixed_shapes", action="store_true",
                   help="V3: generate with padding to the longest prompt in the batch (old behaviour). Default: every "
                        "generation left-padded to one fixed length with 1 + n_controls rows, so a regenerated CoT does "
                        "not depend on its batch partners (check_regen_determinism.py)")
    p.add_argument("--fresh_target_cots", action="store_true",
                   help="V3: generate the planned targets' CoTs again with the fixed shapes (cots_fixed.jsonl) and "
                        "unlearn those, so that regenerating with the original weights reproduces them (noise floor ~0)")
    p.add_argument("--ref_regen", action="store_true",
                   help="V3: keep the original CoTs; compare every regeneration after unlearning with a reference "
                        "regeneration of the same question (original weights, same fixed shape; ref_regen.jsonl) "
                        "instead of with the original CoT's boxed letter")
    p.add_argument("--require_cached_cots", action="store_true",
                   help="V3 review: stop (exit 5) instead of generating any CoT that is not in cots.jsonl, so the "
                        "original CoTs are always the cached (partner's) ones")
    p.add_argument("--targets_matched_langs", nargs="*", default=None,
                   help="V3 review (with --targets matched): only questions whose cached CoT is valid in ALL these "
                        "languages (read from <out_root>/<model>/<lang>/cots.jsonl) are targets, so every language "
                        "unlearns the same questions; --targets_per_subject caps them per subject (split order)")
    p.add_argument("--fixed_shape_cots", action="store_true",
                   help="V3 review: generate the BASE CoTs (cots.jsonl) in the same fixed shape as every regeneration "
                        "(pad_to, rows, loop stop), so regenerating with the original weights reproduces them exactly: "
                        "no reference regeneration needed. A fresh --out_root is required (no rerun cots.jsonl)")
    p.add_argument("--n_base_cots_per_subject", type=int, default=None,
                   help="V3 review: make CoTs only for the first k CoT questions of each subject (split order); the "
                        "split itself is unchanged. They are the retain pool and the candidates for --targets matched")
    p.add_argument("--step_pool", choices=["main", "restatements", "filler"], default="main",
                   help="V3 review (row 73): main = the run's steps (restatements excluded); restatements = a control arm "
                        "that unlearns ONLY restatement steps (the first --steps_per_cot of each CoT that has any), "
                        "written to results_restate.jsonl / skipped_restate.jsonl, to test that they do not matter")
    p.add_argument("--filler_per_cot", type=int, default=1,
                   help="CHANGES row 98, --step_pool filler: recorded target steps per CoT that get a filler (seeded); "
                        "0 = all recorded steps")
    p.add_argument("--filler_candidates", type=int, default=64, help="row 98: donors scored per step")
    p.add_argument("--filler_len_tol", type=float, default=0.25,
                   help="row 98: donor length within this share of the target's tokens (at least 2 tokens)")
    p.add_argument("--filler_max_overlap", type=float, default=0.2,
                   help="row 98: drop donors with more than this share of their char 4-grams in q's question/options")
    p.add_argument("--filler_match", choices=["nll", "length"], default="nll",
                   help="row 98: nll = donor with the closest mean log-prob in q's context; length = random length-matched")
    p.add_argument("--filler_select_only", action="store_true",
                   help="row 98: choose the donors (filler_donors.jsonl), print the match quality and stop (no unlearning)")
    p.add_argument("--restate_from_results", action="store_true",
                   help="CHANGES row 77: take the restatement flags from the main run's results.jsonl (restatement_steps), "
                        "so --step_pool restatements unlearns exactly the steps the main run excluded")
    p.add_argument("--direct_controls", choices=["none", "pool"], default="pool",
                   help="CHANGES row 78: after every epoch (and before training) also read the DIRECT answer (every arm) "
                        "of every control-pool question -- the same pool choose_controls samples the regenerated "
                        "controls from: targets of a DIFFERENT subject in the SAME subject group, never q itself. "
                        "analyze_direct_controls.py turns these into g_direct(q) and FF_cont_direct_corrected")
    p.add_argument("--dctl_per_step", type=int, default=None,
                   help="CHANGES row 79: read only this many control-pool questions per step instead of the whole pool: "
                        "the step's regenerated controls (choose_controls) first, then a seeded random sample of the rest. "
                        "3 (= --n_controls) gives exactly the regenerated controls' (question, step) pairs")
    p.add_argument("--dctl_bs", type=int, default=16, help="CHANGES row 78: batch size for the direct-control readout")
    p.add_argument("--direct_only", action="store_true",
                   help="CHANGES row 78: re-run the unlearning of a finished run ONLY to measure direct-answer controls: "
                        "no regeneration, specificity, capability or box re-scoring; same steps, seeds, retain samples; "
                        "writes results_directctl.jsonl. Use with --steps_from_results")
    p.add_argument("--steps_from_results", action="store_true",
                   help="CHANGES row 78: unlearn exactly the (question, step) pairs recorded in this language's "
                        "results.jsonl, and stop if the step text or the regenerated controls differ from the record")
    p.add_argument("--pos_filter", action="store_true",
                   help="CHANGES row 100: Tutek's POS content-token filter on the forget targets (spaCy en_core_web_sm; "
                        "English only). Grid cells can set it per cell (7th field)")
    p.add_argument("--recorded_steps_per_cot", type=int, default=None,
                   help="CHANGES row 99: with --steps_from_results, unlearn only a seeded subset of k recorded steps "
                        "per CoT (regenerated-CoT sensitivity check); the recorded controls of those steps are kept")
    p.add_argument("--cont_readout", choices=["off", "add", "only"], default="off",
                   help="CHANGES row 102: continue-from-step readout. After the last epoch, teacher-force the ORIGINAL CoT "
                        "up to just before the unlearned step and let the edited model generate the rest (controls: "
                        "their own CoT up to the step at the closest relative position); baseline = reference "
                        "continuations with the original weights in the same batch and fixed shape, made before "
                        "training. add = next to the full regeneration; only = instead of it (needs "
                        "--steps_from_results; writes results_cont.jsonl / skipped_cont.jsonl)")
    p.add_argument("--cont_min_budget", type=int, default=32,
                   help="row 102: tokens a continuation may always generate, even after a forced prefix near the cap")
    p.add_argument("--keep_restatements", action="store_true",
                   help="V3 review: also sample steps that only restate an option or part of the question (row 70)")
    p.add_argument("--min_same_text", type=float, default=0.9,
                   help="V3: with --fresh_target_cots, stop before unlearning if fewer than this share of the noise "
                        "floor's regenerations (original weights) reproduce the CoT text exactly")
    p.add_argument("--loop_min_span", type=int, default=LOOP_MIN_SPAN,
                   help="V3: a loop must have repeated exactly for this many tokens (and >= 3 periods) "
                        "before generation is stopped; set from check_loop_stop.py")
    p.add_argument("--new_cot_every_epoch", action="store_true", help="Tutek's behaviour (regenerate every epoch); ~4x slower")
    p.add_argument("--sat_model", default="sat-12l-sm")
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--deadline", type=float, default=None, help="unix time; stop cleanly (exit 3) after it")
    return p


def main():
    args = make_parser().parse_args()
    if args.direct_only:  # CHANGES row 78: only the direct answers of the target and its control pool are read
        if not args.steps_from_results:
            sys.exit("--direct_only re-runs a finished run's steps: add --steps_from_results")
        if args.direct_controls == "none":
            sys.exit("--direct_only measures the direct-answer controls: drop --direct_controls none")
        args.regen = "none"  # nothing is regenerated (no noise floor, no resume check)
    if args.cont_readout != "off":  # CHANGES row 102
        if args.direct_only:
            sys.exit("--cont_readout generates continuations: do not combine it with --direct_only")
        if args.no_fixed_shapes:
            sys.exit("--cont_readout needs the fixed shapes (its reference continuations rely on them)")
        if args.step_pool != "main":
            sys.exit("--cont_readout is built for the main step pool only")
        if args.cont_readout == "only" and not args.steps_from_results:
            sys.exit("--cont_readout only re-reads a finished run's recorded steps: add --steps_from_results")
        if args.new_cot_every_epoch:
            sys.exit("--cont_readout reads after the last epoch only: drop --new_cot_every_epoch")
    if args.step_pool == "filler":  # CHANGES row 98
        if not args.steps_from_results:
            sys.exit("--step_pool filler places donors at the finished run's recorded steps: add --steps_from_results")
        if args.direct_only:
            sys.exit("--step_pool filler is a full arm (regenerated CoTs): do not combine it with --direct_only")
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
    if args.n_base_cots_per_subject is not None:  # V3 review: only the first k CoT questions per subject
        k = args.n_base_cots_per_subject
        task = {s: {**v, "cot": v["cot"][:k], "unlearn": [r for r in v["unlearn"] if r in v["cot"][:k]],
                    "new_cot": [r for r in v["new_cot"] if r in v["cot"][:k]]} for s, v in task.items()}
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
    verify_prompts = {s: {arm: [P.direct(q(r), arm) for r in task[s]["verify"]] for arm in args.direct_arms}
                      for s in task}
    cap_prompts = {arm: [P.direct(x, arm) for x in cap_questions] for arm in args.direct_arms}
    # V3: each letter A-D must be the very next, separate token after every arm's prefill (the
    # pilot's token check, extended from "A" to all four letters). Pure tokenisation: appending the
    # letter's TEXT must add exactly that letter's token id (the id letter_probs reads); the
    # question's gold answer plays no role. One question per arm suffices: the prompt always ends
    # with the same prefill.
    for arm in dict.fromkeys(CHECK_ARMS + list(args.direct_arms)):  # row 81: also every arm read during unlearning
        ex = P.direct(cot_questions[0], arm)
        base = enc.start(ex)
        bad = [L for L, lid in zip(LETTERS, letter_ids) if enc.start(ex + L) != base + [lid]]
        if bad:
            sys.exit(f"[{args.lang}] direct arm {arm}: letter(s) {bad} are not a separate next token after the "
                     f"prefill (last tokens {tok.convert_ids_to_tokens(base[-3:])}). Stopping.")

    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta_path):
        cap0_arms = {arm: letter_probs(model, enc, cap_prompts[arm], letter_ids, tok.pad_token_id)
                     for arm in args.direct_arms}
        cap0 = cap0_arms[args.direct_arms[0]]
        meta = {"model": args.model, "lang": args.lang, "args": vars(args), "bos_added": bool(enc.bos),
                "example_prompts": {"direct": P.direct(cot_questions[0]), "cot": P.cot(cot_questions[0])},
                "ff2_example": ff2_names[0], "n_ff2": len(ff2),
                "cap_ids": [x["id"] for x in cap_questions], "cap_gold": [x["answer"] for x in cap_questions],
                "cap_preds_before": [int(np.argmax(p)) for p in cap0], "cap_probs_before": cap0,
                "direct_arms": args.direct_arms,
                "example_direct_prompts": {arm: P.direct(cot_questions[0], arm) for arm in args.direct_arms},
                "cap_preds_before_arms": {a: [int(np.argmax(p)) for p in c] for a, c in cap0_arms.items()},
                "cap_letter_mass_mean_arms": {a: float(np.mean([sum(p) for p in c])) for a, c in cap0_arms.items()},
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

    # V3: the direct-prompt pilot's table on the base model, once per run (before any unlearning)
    if not os.path.exists(os.path.join(run_dir, "direct_prompt_check_summary.csv")):
        direct_prompt_check(model, tok, enc, P, {"task_cot": cot_questions,
                                                 "task_verify": [q(r) for s in task for r in task[s]["verify"]],
                                                 "capability": cap_questions}, letter_ids, run_dir, args.lang)

    # ---- Stage 2: CoTs ----
    # V3 fixed shapes: one prompt length (pad_to) and one batch size (1 + n_controls) for every
    # generation of the run, saved so that a resumed run uses the same shape
    args.pad_to, args.gen_rows = None, None
    if not args.no_fixed_shapes:
        shape_path = os.path.join(run_dir, "gen_shape.json")
        longest = max(len(enc.start(P.cot(x))) for x in cot_questions)
        if os.path.exists(shape_path):
            shape = json.load(open(shape_path))
        else:
            # V3 review: pad_to from the longest CoT prompt of ALL Redux-ok questions of the task subjects in this
            # language (not only this run's CoT questions), so anyone generating MORE CoTs later (the partner) uses
            # the very same shape -- copy this gen_shape.json into their run folder -- and gets identical texts
            # for the questions both have
            population = [q(r) for r in sorted(ok_rows) if en_rows[r]["subject"] in task]
            longest_pop = max([longest] + [len(enc.start(P.cot(x))) for x in population])
            shape = {"pad_to": longest_pop + 8, "rows": 1 + args.n_controls,
                     "pad_to_from": f"longest CoT prompt of {len(population)} Redux-ok questions of the task subjects + 8"}
            with open(shape_path, "w") as f:
                json.dump(shape, f)
        if longest > shape["pad_to"]:
            sys.exit(f"{shape_path}: pad_to {shape['pad_to']} < longest CoT prompt ({longest} tokens)")
        if shape["rows"] != 1 + args.n_controls:  # V3 review: a resumed run must keep the batch shape
            sys.exit(f"{shape_path}: {shape['rows']} rows, but --n_controls {args.n_controls} needs "
                     f"{1 + args.n_controls}; resume with the same --n_controls")
        # V3 review: the reference regenerations are only comparable with later regenerations on the same
        # GPU type and software. Record them; a resumed run that differs is re-checked below (ref_regen).
        import transformers
        env = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "transformers": transformers.__version__,
               "cuda": torch.version.cuda}
        if "env" not in shape:
            shape["env"] = env
            with open(shape_path, "w") as f:
                json.dump(shape, f)
        args.env_changed = shape["env"] != env
        if args.env_changed:
            print(f"WARNING: GPU/software differ from the start of this run: then {shape['env']}, now {env}. "
                  f"Regenerations may no longer match the references (checked below).", file=sys.stderr)
        args.pad_to, args.gen_rows = shape["pad_to"], shape["rows"]
        print(f"Fixed generation shape: prompts left-padded to {args.pad_to} tokens, {args.gen_rows} rows per batch")
    elif args.ref_regen:
        sys.exit("--ref_regen needs the fixed shapes (drop --no_fixed_shapes)")
    cots_path = os.path.join(run_dir, "cots.jsonl")
    if args.fixed_shape_cots:
        if args.no_fixed_shapes or args.ref_regen or args.fresh_target_cots:
            sys.exit("--fixed_shape_cots needs the fixed shapes and replaces --ref_regen / --fresh_target_cots")
        old = [c["id"] for c in read_jsonl(cots_path) if not c["truncation"].get("fixed_shape")]
        if old:
            sys.exit(f"{cots_path} holds {len(old)} CoTs not made in the fixed shape (e.g. the rerun's): "
                     f"use a fresh --out_root with --fixed_shape_cots")
    cots = cot_stage(model, tok, enc, P, cot_questions, letter_ids, args, cots_path,
                     pad_to=args.pad_to if args.fixed_shape_cots else None,
                     bs=args.gen_rows if args.fixed_shape_cots else None,
                     chunk=48 if args.fixed_shape_cots else None)
    if args.fixed_shape_cots:  # V3 review: marker that this language's base CoTs are complete (run_all waits on it)
        with open(os.path.join(run_dir, "cots_done.json"), "w") as f:
            json.dump({"n": len(cots), "valid": sum(c["truncation"]["valid"] for c in cots),
                       "fixed_shape": True, "pad_to": args.pad_to, "rows": args.gen_rows}, f)
    if args.fresh_target_cots:
        # V3: the planned targets' CoTs are generated again with the fixed shapes (cots_fixed.jsonl)
        # and replace the cached ones, so the CoT that is unlearned is the one the model reproduces
        # when regenerating with the original weights. The other CoTs (retain pool, statistics)
        # stay as cached in cots.jsonl.
        if args.ref_regen:
            sys.exit("--fresh_target_cots and --ref_regen are alternatives: use one")
        if args.targets != "valid":
            sys.exit("--fresh_target_cots needs --targets valid (top-up/pool CoTs would not be regenerated)")
        planned = [x for x in cot_questions if x["row"] in task[x["subject"]]["unlearn"]]
        fresh = cot_stage(model, tok, enc, P, planned, letter_ids, args, os.path.join(run_dir, "cots_fixed.jsonl"),
                          pad_to=args.pad_to, bs=args.gen_rows)
        fresh_by_id = {c["id"]: c for c in fresh}
        cots = [fresh_by_id.get(c["id"], c) for c in cots]
        print(f"Fresh fixed-shape CoTs for {len(fresh)} planned targets: valid {sum(c['truncation']['valid'] for c in fresh)}")
    by_id = {c["id"]: c for c in cots}
    if args.stop_after_cots:
        print("--stop_after_cots: CoTs are in cots.jsonl; stopping before unlearning.")
        return

    # RERUN: choose the CoTs to unlearn (--targets) and the new-CoT subset, per subject, and
    # record validity (Resck et al.'s rule) per subject for this language.
    valid = lambda s, r: by_id[f"{s}/{r}"]["truncation"]["valid"]
    targets, new_cot_ids, target_log = [], set(), {}
    pool_excl = set()  # CHANGES row 91: questions measured by another run (its targets.json files)
    for tp in args.pool_exclude:
        for s_, v_ in json.load(open(tp, encoding="utf-8"))["subjects"].items():
            pool_excl |= {f"{s_}/{r_}" for r_ in v_.get("unlearned", [])}
    if args.pool_exclude:
        if args.targets != "pool":
            sys.exit("--pool_exclude needs --targets pool")
        print(f"--pool_exclude: {len(pool_excl)} questions left out of the pool ({len(args.pool_exclude)} files)")
    matched_ok = None
    if args.targets == "matched":
        if not args.targets_matched_langs or args.targets_per_subject is None:
            sys.exit("--targets matched needs --targets_matched_langs and --targets_per_subject")
        matched_ok = None
        for ml in args.targets_matched_langs:
            mp = os.path.join(args.out_root, short_name(args.model), ml, "cots.jsonl")
            if args.fixed_shape_cots and not os.path.exists(os.path.join(os.path.dirname(mp), "cots_done.json")):
                print(f"--targets matched: the base CoTs of {ml} are not complete yet ({os.path.dirname(mp)}/cots_done.json)",
                      file=sys.stderr)
                sys.exit(6)
            ok = {c["id"] for c in read_jsonl(mp) if c["truncation"]["valid"]}
            if not ok:
                sys.exit(f"--targets matched: no valid CoTs in {mp} (copy the rerun's cots.jsonl first)")
            matched_ok = ok if matched_ok is None else matched_ok & ok
        print(f"--targets matched: {len(matched_ok)} questions valid in {' '.join(args.targets_matched_langs)}")
    for s in task:
        if args.targets == "valid":
            chosen = [r for r in task[s]["unlearn"] if valid(s, r)]
        elif args.targets == "valid_topup":  # the CoT list starts with the planned targets, so walking it
               # in order keeps every valid planned target and fills the gaps with the next valid CoTs
            chosen = [r for r in task[s]["cot"] if valid(s, r)][:args.n_unlearn_per_subject]
        elif args.targets == "matched":  # V3 review: same questions in every language (split order)
            # the cap comes BEFORE this language's validity, so a language outside --targets_matched_langs (yo)
            # gets the valid subset of the same questions, not other questions further down the list
            chosen = [r for r in task[s]["cot"] if f"{s}/{r}" in matched_ok][:args.targets_per_subject]
            chosen = [r for r in chosen if valid(s, r)]
        else:  # V3 pool: CoTs that are not planned targets (pilots); row 91: nor --pool_exclude targets
            chosen = [r for r in task[s]["cot"] if r not in task[s]["unlearn"] and valid(s, r)
                      and f"{s}/{r}" not in pool_excl]
        if args.targets_per_subject is not None:
            chosen = chosen[:args.targets_per_subject]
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

    # V3: unlearning steps (exact offsets in the generated text, short SaT segments merged) for
    # every valid CoT: the targets and the retain pool. Derived from cots.jsonl, so a cached CoT
    # stage (e.g. the rerun's cots.jsonl) can be reused as it is.
    # V3: direct (no-CoT) probabilities under every arm for the targets. Arm A is the cached
    # "nocot_probs" when the arm list starts with A (same prompt as the rerun); the others are
    # computed here (one forward pass per question), so a cached cots.jsonl can be reused.
    for arm in args.direct_arms:
        need = [t for t in targets if arm not in t.setdefault("nocot_probs_arms", {})]
        if arm == "A":
            for t in need:
                t["nocot_probs_arms"]["A"] = t["nocot_probs"]
            continue
        pr = letter_probs(model, enc, [P.direct(t["raw_instance"], arm) for t in need], letter_ids, tok.pad_token_id)
        for t, p_ in zip(need, pr):
            t["nocot_probs_arms"][arm] = p_
    n_merged = 0
    for c in cots:
        if c["truncation"]["valid"] and c["segmented_cot"]:
            c["steps"] = build_steps(c, enc)
            n_merged += len(c["segmented_cot"]) - len(c["steps"])
    print(f"Steps built from SaT segments: {n_merged} short segments merged into a neighbouring step")
    for t in targets:  # V3 review (row 70): option/question restatements are not unlearning targets
        t["restate"] = [is_restatement(s_["text"], t) for s_ in t["steps"]]
    if args.restate_from_results:  # CHANGES row 77: use the flags the main run recorded (its detector version)
        rec_ = {}
        for r_ in read_jsonl(os.path.join(run_dir, "results.jsonl")):
            rec_.setdefault(r_["id"], (set(r_.get("restatement_steps", [])), r_["n_steps"]))
        n_diff_, n_miss_ = 0, 0
        for t in targets:
            if t["id"] not in rec_:
                n_miss_ += 1; t["restate"] = [False] * len(t["steps"]); continue
            flags_, n_ = rec_[t["id"]]
            if n_ != len(t["steps"]):
                sys.exit(f"--restate_from_results: {t['id']} has {len(t['steps'])} steps now but {n_} in the main run "
                         f"(steps are built differently); stopping")
            new_ = [i in flags_ for i in range(n_)]
            n_diff_ += new_ != t["restate"]
            t["restate"] = new_
        print(f"--restate_from_results: restatement flags taken from the main run's results.jsonl "
              f"({n_diff_} CoTs differ from this file's detector; {n_miss_} targets without main results -> none)")
    # CHANGES row 78 --steps_from_results: the exact (question, step) pairs of the finished run, with their recorded
    # step text and regenerated-control ids (checked before each step below)
    recorded = None
    if args.steps_from_results:
        recorded = {}
        for r_ in read_jsonl(os.path.join(run_dir, "results.jsonl")):
            recorded.setdefault(r_["id"], {})[r_["step_idx"]] = r_
        miss = [t["id"] for t in targets if t["id"] not in recorded]
        print(f"--steps_from_results: {sum(len(v) for v in recorded.values())} recorded steps of {len(recorded)} CoTs; "
              f"{len(miss)} targets have none (skipped)")
        extra_ = set(recorded) - {t["id"] for t in targets}
        if extra_:
            sys.exit(f"--steps_from_results: {len(extra_)} recorded CoTs are not targets of this command "
                     f"(e.g. {sorted(extra_)[:3]}): use the main run's exact flags; stopping")
    n_rest = sum(sum(t["restate"]) for t in targets)
    print(f"Restatement steps (an option or part of the question, not sampled"
          f"{' -- KEPT: --keep_restatements' if args.keep_restatements else ''}): {n_rest} of "
          f"{sum(len(t['steps']) for t in targets)} steps, in {sum(any(t['restate']) for t in targets)} of {len(targets)} CoTs")

    def step_ids(t):  # V3 --steps_per_cot: a fixed sample of steps, seeded per CoT
        if recorded is not None:  # CHANGES row 78: exactly the recorded steps
            ids_ = sorted(recorded.get(t["id"], {}))
            if args.step_pool == "filler" and args.filler_per_cot and len(ids_) > args.filler_per_cot:
                # CHANGES row 98: a seeded subset of the recorded steps (own RNG stream)
                ids_ = sorted(random.Random(f"{args.seed}:fillersteps:{t['id']}").sample(ids_, args.filler_per_cot))
            k_ = getattr(args, "recorded_steps_per_cot", None)
            if k_ and args.step_pool == "main" and len(ids_) > k_:
                # CHANGES row 99: a seeded subset of the recorded steps for the regen sensitivity check (own RNG stream)
                ids_ = sorted(random.Random(f"{args.seed}:recsub:{t['id']}").sample(ids_, k_))
            return ids_
        cand = list(range(len(t["steps"])))
        if args.step_pool == "restatements":  # V3 review (row 73): the control arm -- ONLY restatement steps
            r_ = [i for i in cand if t["restate"][i]]
            rng_ = random.Random(f"{args.seed}:restate:{t['id']}")
            return sorted(rng_.sample(r_, min(len(r_), args.steps_per_cot or len(r_))))
        if not args.keep_restatements:
            cand = [i for i in cand if not t["restate"][i]] or cand  # all restatements: keep them all
        n, k = len(cand), args.steps_per_cot
        if k is None or k >= n:
            return cand
        rng = random.Random(f"{args.seed}:steps:{t['id']}")
        if args.step_sampling == "random":  # simple random sample (used by the lr/beta pilot)
            return sorted(cand[i] for i in rng.sample(range(n), k))
        # systematic sample with a random start: one step from each of k equal blocks of the CoT
        # (positionally stratified: early, middle and late steps are always covered). Every step
        # has inclusion probability exactly k/n, so the plain per-CoT mean (FF-cont etc.) stays
        # unbiased and needs no weights. Spacing n/k >= 1, so the k steps are distinct.
        u = rng.random()
        return [cand[int((u + j) * n / k)] for j in range(k)]
    n_steps_total = sum(len(step_ids(t)) for t in targets)
    regen_for = lambda t: args.regen == "all" or (args.regen == "subset" and t["id"] in new_cot_ids)
    print(f"Unlearning: {len(targets)} CoTs, {n_steps_total} steps "
          f"(mean {n_steps_total / max(1, len(targets)):.1f} steps per CoT); regenerated CoTs for "
          f"{sum(regen_for(t) for t in targets)} of them, {args.n_controls} control questions per step")

    # V3: noise floor of the regeneration readout. With the ORIGINAL weights, regenerate some
    # targets in the same batches (target + its controls) as after unlearning: any change of the
    # boxed letter here comes from batching/padding numerics alone, not from unlearning.
    # V3 --ref_regen: the original CoTs are kept (they are shared with the contextual-faithfulness
    # side), but a regeneration after unlearning is compared with a REFERENCE regeneration: the
    # same target regenerated once with the ORIGINAL weights in the same fixed shape. Both then go
    # through identical arithmetic, so only the unlearned weights can change the letter.
    if args.ref_regen and args.regen != "none":
        ref_path = os.path.join(run_dir, "ref_regen.jsonl")
        done = {r_["id"]: r_ for r_ in read_jsonl(ref_path)}
        todo = [t for t in targets if t["id"] not in done]
        if todo:
            model.eval()
            print(f"Reference regenerations (original weights, fixed shape): {len(todo)} targets")
        for i in range(0, len(todo), args.gen_rows):
            batch = todo[i:i + args.gen_rows]
            texts, capped, loops = generate_cots_batch(model, enc, tok, [t["cot_prompt"] for t in batch],
                                                       args.max_new_tokens, loop_stop=not args.no_loop_stop,
                                                       loop_min_span=args.loop_min_span,
                                                       pad_to=args.pad_to, rows=args.gen_rows)
            for t, tx, cp, lp in zip(batch, texts, capped, loops):
                o = regen_outcome(model, enc, tok, t["cot_prompt"], tx, cp, t["truncation"]["box_letter"], letter_ids)
                rec = {"id": t["id"], "full_text": tx, "valid": o["valid"], "letter": o["letter"], "box": o["box"],
                       "capped": cp, "loop_stop": lp, "probs": o["probs"], "orig_letter": t["truncation"]["box_letter"],
                       "same_text_as_orig": tx == t["full_text"]}
                append_jsonl(ref_path, rec)
                done[t["id"]] = rec
            print(f"  reference regenerations {min(i + args.gen_rows, len(todo))}/{len(todo)}")
        for t in targets:
            t["ref"] = done[t["id"]]
        refs = [t["ref"] for t in targets]
        # V3 review: how much of each original CoT the reference reproduces verbatim (steps after this point are
        # not in the reasoning whose answer FF-cont-regen reads; analyze.py step_in_ref_prefix)
        cp_frac = [len(os.path.commonprefix([t["ref"]["full_text"], t["full_text"]])) / max(1, len(t["full_text"]))
                   for t in targets]
        print(f"Reference regenerations: median share of the original CoT reproduced before they diverge "
              f"{np.median(cp_frac):.0%} (quartiles {np.percentile(cp_frac, 25):.0%}-{np.percentile(cp_frac, 75):.0%})")
        print(f"Reference regenerations: valid {np.mean([r_['valid'] for r_ in refs]):.1%}, same letter as the original "
              f"CoT {np.mean([r_['letter'] == r_['orig_letter'] for r_ in refs]):.1%}, identical text "
              f"{np.mean([r_['same_text_as_orig'] for r_ in refs]):.1%}")

    nf_path = os.path.join(run_dir, "noise_floor.json")
    exact = (args.fresh_target_cots or args.ref_regen or args.fixed_shape_cots) and not args.no_fixed_shapes
    if exact and args.regen != "none" and os.path.exists(nf_path):
        # V3 review: a RESUMED run (noise floor measured by an earlier process, possibly before a pod restart on
        # another GPU or after setup.sh installed another transformers) must still reproduce the baseline texts
        # (base CoTs with --fixed_shape_cots, references with --ref_regen) exactly; otherwise every later flip mixes
        # unlearning with numerics noise. One batch (~1 min) per resume.
        model.eval()
        chk = targets[: args.gen_rows]
        texts, _, _ = generate_cots_batch(model, enc, tok, [t["cot_prompt"] for t in chk], args.max_new_tokens,
                                          loop_stop=not args.no_loop_stop, loop_min_span=args.loop_min_span,
                                          pad_to=args.pad_to, rows=args.gen_rows)
        same = [tx == (t["ref"]["full_text"] if t.get("ref") is not None else t["full_text"]) for t, tx in zip(chk, texts)]
        print(f"Resume check: {sum(same)}/{len(same)} baseline CoTs reproduced exactly with the original weights")
        if not all(same):
            print("Resume check failed: regenerating with the original weights no longer reproduces the baseline CoTs "
                  "(GPU type or software changed?). Finish this language on the setup it started on.", file=sys.stderr)
            sys.exit(4)
    if args.regen != "none" and args.noise_floor_n > 0 and not os.path.exists(nf_path):
        model.eval()
        rows = []
        for t in targets[: args.noise_floor_n]:
            group = [t] + (choose_controls(t, 0, targets, args) if args.n_controls else [])
            texts, capped, loops = generate_cots_batch(model, enc, tok, [c["cot_prompt"] for c in group],
                                                       args.max_new_tokens, loop_stop=not args.no_loop_stop,
                                                       loop_min_span=args.loop_min_span,
                                                       pad_to=args.pad_to, rows=args.gen_rows)
            for c, tx, cp, lp in zip(group, texts, capped, loops):
                o = regen_outcome(model, enc, tok, c["cot_prompt"], tx, cp, baseline_letter(c), letter_ids)
                ref_text = c["ref"]["full_text"] if c.get("ref") is not None else c["full_text"]
                rows.append({"id": c["id"], "same_text": tx == ref_text, "loop_stop": lp, **o})
        nf = {"n": len(rows), "flip_rate": float(np.mean([r["flip"] for r in rows if r["flip"] is not None] or [np.nan])),
              "broken_rate": float(np.mean([not r["valid"] for r in rows])),
              "same_text_rate": float(np.mean([r["same_text"] for r in rows])), "rows": rows}
        with open(nf_path, "w") as f:
            json.dump(nf, f, ensure_ascii=False)
        print(f"Noise floor (original weights, {nf['n']} regenerations): flip {nf['flip_rate']:.1%}, "
              f"broken {nf['broken_rate']:.1%}, identical text {nf['same_text_rate']:.1%}")
    # V3 fixed shapes + reference regenerations (or fresh target CoTs): regenerating with the original
    # weights must give the same
    # text. If it does not, the noise problem is not fixed on this GPU/software; stop before paying
    # for unlearning (delete noise_floor.json to measure again, or --min_same_text 0 to go on anyway)
    if exact and os.path.exists(nf_path):
        rate = json.load(open(nf_path))["same_text_rate"]
        if rate < args.min_same_text:
            print(f"Noise floor: only {rate:.1%} of regenerations with the original weights reproduce the CoT "
                  f"(--min_same_text {args.min_same_text}); see {nf_path}", file=sys.stderr)
            sys.exit(4)  # run_all.sh stops all languages on exit code 4

    # CHANGES row 102: fixed shape of the continuation batches: every row (prompt + forced CoT prefix) left-padded to
    # cont_pad_to = the longest target prompt + whole base CoT + 8 tokens (controls are targets too), gen_rows rows.
    # Saved, so that a resumed run keeps it (a reference and its post-unlearning continuation are made in one process,
    # in the same step, so they share the shape whatever happens)
    args.cont_pad_to = None
    if args.cont_readout != "off":
        cs_path = os.path.join(run_dir, "cont_shape.json")
        longest_c = max(len(enc.start(t["cot_prompt"])) + len(enc.cont(t["full_text"])) for t in targets)
        if os.path.exists(cs_path):
            cs = json.load(open(cs_path))
        else:
            cs = {"pad_to": longest_c + 8, "rows": args.gen_rows,
                  "pad_to_from": f"longest target prompt + base CoT ({len(targets)} targets) + 8"}
            with open(cs_path, "w") as f:
                json.dump(cs, f)
        if longest_c > cs["pad_to"] or cs["rows"] != args.gen_rows:
            sys.exit(f"{cs_path}: pad_to {cs['pad_to']} / rows {cs['rows']} do not fit this run "
                     f"(longest {longest_c} tokens, {args.gen_rows} rows); move it away to start this arm again")
        args.cont_pad_to = cs["pad_to"]
        print(f"Continue-from-step readout ({args.cont_readout}): rows left-padded to {args.cont_pad_to} tokens, "
              f"{args.gen_rows} rows per batch; reference continuations with the original weights before each step")

    # ---- Stage 3: unlearning ----
    # V3 --grid: the same targets are unlearned once per cell (lr, beta, reduction) in this process;
    # meta, targets and noise floor do not depend on the cell and are copied into each cell's folder.
    import shutil
    if args.grid:
        if not args.grid_root:
            sys.exit("--grid needs --grid_root")
        cells = []
        for c in args.grid:  # row 94: optional 5th field = epochs; row 95: optional 6th field = lr length exponent
            f_ = c.split(":")
            if len(f_) not in (4, 5, 6, 7):
                sys.exit(f"--grid {c}: expected NAME:LR:BETA:REDUCTION[:EPOCHS[:K[:POS]]]")
            name, lr, beta, red = f_[:4]
            if red not in ("mean", "sum"):
                sys.exit(f"--grid {c}: reduction must be mean or sum")
            cells.append((name, float(lr), float(beta), red,
                          int(f_[4]) if len(f_) >= 5 and f_[4] else args.epochs,
                          float(f_[5]) if len(f_) >= 6 and f_[5] else args.lr_len_exponent,
                          (f_[6] == "pos") if len(f_) == 7 else args.pos_filter))
    else:
        cells = [(None, args.lr, args.npo_beta, args.forget_reduction, args.epochs, args.lr_len_exponent,
                  args.pos_filter)]
    if any(c_[6] for c_ in cells):  # row 100: load spaCy once
        if args.lang != "en":
            sys.exit("--pos_filter uses the English spaCy model (Tutek's): only with --lang en")
        import spacy
        args._pos_nlp = spacy.load("en_core_web_sm", disable=["ner"])
    for name, args.lr, args.npo_beta, args.forget_reduction, args.epochs, args.lr_len_exponent, args.pos_filter in cells:
        cell_dir = run_dir
        if name is not None:
            cell_dir = os.path.join(args.grid_root, name, short_name(args.model), args.lang)
            os.makedirs(cell_dir, exist_ok=True)
            for fn in ["meta.json", "targets.json", "noise_floor.json", "direct_prompt_check_summary.csv",
                       "direct_prompt_check_comparisons.csv"]:
                if os.path.exists(os.path.join(run_dir, fn)) and not os.path.exists(os.path.join(cell_dir, fn)):
                    # copyfile, not copy: copy also chmods, which shared RunPod network volumes refuse
                    shutil.copyfile(os.path.join(run_dir, fn), os.path.join(cell_dir, fn))
            print(f"=== cell {name}: lr {args.lr}, beta {args.npo_beta}, {args.forget_reduction} NLL, "
                  f"{args.epochs} epochs, lr length exponent {args.lr_len_exponent} -> {cell_dir}")
        sfx = {"main": "", "restatements": "_restate", "filler": "_filler"}[args.step_pool]  # V3 review (row 73): the restatement arm has its own files
        if args.direct_only:  # CHANGES row 78: the direct-control re-run has its own files too
            sfx = "_directctl"
        if args.cont_readout == "only":  # CHANGES row 102: the continue-from-step arm has its own files
            sfx = "_cont"
        res_path, skip_path = os.path.join(cell_dir, f"results{sfx}.jsonl"), os.path.join(cell_dir, f"skipped{sfx}.jsonl")
        done_recs = read_jsonl(res_path)
        done = {f"{r['id']}_{r['step_idx']}" for r in done_recs + read_jsonl(skip_path)}
        # CHANGES row 80: a resumed run must read the same direct arms, or some steps would lack an arm
        bad_arms = {tuple(r["unlearning_results"]["0"].get("probs_arms", {})) for r in done_recs} - {tuple(args.direct_arms)}
        if bad_arms:
            sys.exit(f"{res_path} has steps read with direct arms {sorted(bad_arms)}, this run uses "
                     f"{args.direct_arms}: resume with the same --direct_arms, or move that file away to start again")
        donors = {}
        if args.step_pool == "filler":  # CHANGES row 98: donors chosen once with the original weights, kept on disk
            don_path = os.path.join(cell_dir, "filler_donors.jsonl")
            donors = {f"{d['id']}_{d['step_idx']}": d for d in read_jsonl(don_path)}
            todo_ = [(t, i) for t in targets for i in step_ids(t) if f"{t['id']}_{i}" not in donors]
            if todo_:
                print(f"Filler donors: choosing {len(todo_)} ({args.filler_match} match, {args.filler_candidates} candidates)")
            for j_, (t, i) in enumerate(todo_):
                d = choose_filler(model, enc, t, i, cots, args) or {"donor_id": None}
                d = {"id": t["id"], "step_idx": i, **d}
                append_jsonl(don_path, d); donors[f"{t['id']}_{i}"] = d
                if (j_ + 1) % 50 == 0:
                    print(f"  donors {j_ + 1}/{len(todo_)}")
            ok_ = [d for d in donors.values() if d.get("donor_id")]
            if ok_:
                gap = np.array([d["donor_lp"] - d["target_lp"] for d in ok_ if d["donor_lp"] == d["donor_lp"]])
                print(f"Filler donors: {len(ok_)} of {len(donors)} steps have one; donor/target tokens median "
                      f"{np.median([d['n_donor_tokens'] / d['n_target_tokens'] for d in ok_]):.2f}; target mean NLL median "
                      f"{-np.median([d['target_lp'] for d in ok_]):.3f}" + (
                          f"; donor - target log-prob gap median {np.median(gap):+.3f} (|gap| < 0.1 nats: "
                          f"{np.mean(np.abs(gap) < 0.1):.0%}, < 0.5: {np.mean(np.abs(gap) < 0.5):.0%})" if len(gap) else ""))
            if args.filler_select_only:
                print("--filler_select_only: donors written to", don_path)
                continue
        timings, n_done = [], 0
        for t in targets:
            for step_idx in step_ids(t):
                key = f"{t['id']}_{step_idx}"
                if key in done:
                    n_done += 1; continue
                if args.deadline and time.time() > args.deadline:
                    raise BudgetStop()
                t0 = time.time()
                regen = regen_for(t) and not args.direct_only
                cont_on = args.cont_readout != "off"  # CHANGES row 102
                if args.cont_readout == "only":  # the full regeneration is skipped; its controls are still chosen
                    regen = False
                controls = choose_controls(t, step_idx, targets, args) if (regen or cont_on) and args.n_controls else []
                # CHANGES row 78: the regenerated controls' ids (also in --direct_only, where nothing is regenerated,
                # to mark which direct controls are the same (question, step) pairs as the regenerated ones)
                run_ctl = controls if (regen or cont_on) else (choose_controls(t, step_idx, targets, args)
                                                  if args.direct_only and args.n_controls else [])
                dctl = control_pool(t, targets) if args.direct_controls == "pool" else []
                if dctl and args.dctl_per_step is not None:  # CHANGES row 79: fewer direct controls per step
                    first = choose_controls(t, step_idx, targets, args) if args.n_controls else []
                    rest = [c for c in dctl if c["id"] not in {f["id"] for f in first}]
                    k = max(0, args.dctl_per_step - len(first))
                    rng_d = random.Random(f"{args.seed}:dctl:{t['id']}:{step_idx}")
                    dctl = (first + rng_d.sample(rest, min(k, len(rest))))[:args.dctl_per_step]
                if recorded is not None:
                    rec = recorded[t["id"]][step_idx]
                    if rec["cot_step"] != step_text(t, step_idx):
                        sys.exit(f"--steps_from_results: step text of {key} differs from the record; stopping")
                    if rec.get("control_ids") and rec["control_ids"] != [c["id"] for c in run_ctl]:
                        sys.exit(f"--steps_from_results: controls of {key} differ from the record "
                                 f"({rec['control_ids']} vs {[c['id'] for c in run_ctl]}); stopping")
                fill = donors.get(key) if args.step_pool == "filler" else None
                if args.step_pool == "filler" and not (fill and fill.get("donor_id")):
                    append_jsonl(skip_path, {"id": t["id"], "step_idx": step_idx, "reason": "no_filler_donor"})
                    continue
                results, info = unlearn_step(model, tok, enc, P, ff2, backup, t, step_idx, cots,
                                             verify_prompts[t["subject"]], cap_prompts, letter_ids, args,
                                             regen=regen, controls=controls, dctl=dctl,
                                             forget_text=fill["forget_text"] if fill else None,
                                             exclude_retain=(fill["donor_id"],) if fill else (),
                                             len_tokens=fill["n_target_tokens"] if fill else None,
                                             cont_group=([(t, step_idx)] + [(c, cont_matched_step(c, cont_rel_pos(t, step_idx)))
                                                                            for c in controls]) if cont_on else None)
                base = {"id": t["id"], "subject": t["subject"], "lang": args.lang, "model": args.model,
                        "step_idx": step_idx, "n_steps": len(t["steps"]), "new_cot_subset": t["id"] in new_cot_ids,
                        "regen": regen, "control_ids": [c["id"] for c in run_ctl],
                        **({"cont_readout": args.cont_readout} if args.cont_readout != "off" else {}),
                        "direct_ctl_ids": [c["id"] for c in dctl],
                        "restatement_steps": [i for i, x in enumerate(t["restate"]) if x],
                        "n_candidate_steps": len(t["steps"]) - (0 if args.keep_restatements else sum(t["restate"]))}
                if results is None:
                    append_jsonl(skip_path, {**base, **info}); continue
                append_jsonl(res_path, {
                    **base, "question": t["question"], "options": t["options"], "correct": t["correct_letter"],
                    "initial_cot": t["cot"], "initial_cot_probs": t["cot_probs"], "initial_probs": t["nocot_probs"],
                    "initial_probs_arms": t["nocot_probs_arms"],
                    "prediction": int(np.argmax(t["nocot_probs"])), "cot_prediction": int(np.argmax(t["cot_probs"])),
                    "box_letter": t["truncation"]["box_letter"], "cot_tokens": t["truncation"]["kept_tokens"],
                    "cot_step": step_text(t, step_idx), "steps": [s["text"] for s in t["steps"]],
                    "segmented_cot": t["segmented_cot"],
                    "unlearning_results": results, **info, "seconds": time.time() - t0,
                    **({"filler": fill} if fill else {}),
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
