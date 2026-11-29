# RIO behavioural track: Pilot Plan v2 (metric consistency across languages)

Handoff for the coding agent. Read in full before writing code. This **supersedes `PILOT_PLAN.md`**
(kept for the record). Items marked **[verify]** are assumptions to check, not facts.

Written 2026-11-29. Target: code ready and the smoke run on Kaggle within a few hours; the full run
(about 12–15 GPU-hours, split over two or more Kaggle sessions) over the next days.

---

## 0. TL;DR for the agent

1. Keep the existing staged, resumable pipeline (`src/`). Extend it; don't rewrite it.
2. Swap our prompts for Resck et al.'s published-code prompts (verbatim), for en, zh, bn, sw (+ yo later).
3. Add languages zh, bn (and yo, optional) to `data.py` and `langid.py`.
4. Add interventions: an Early Answering curve (token- and sentence-based), two Filler variants,
   Adding Mistakes and Paraphrasing (both via an API perturber), plus a no-CoT point.
5. Add two stages: `run_perturb.py` (API, runs locally, no GPU) and `run_continue.py` (Gemma continues
   paraphrased prefixes, Kaggle GPU).
6. Make scoring fast enough (batched, and Early Answering by KV-cache branching).
7. Smoke run on Kaggle → timing → budget calculator → full run.
8. Analysis: per-cell table, agreement matrices per language, two sensitivity checks, perturber
   fidelity, trace viewer.

## 1. Context and research question

- Project: RIO "Language of Reasoning". Team: Tom, Christine; mentor Ej Zhou; Lucas Resck advises.
  Deadlines: draft before Christmas, workshop 9 Jan 2027.
- Base paper: Resck et al. (2026), *The Reliance Hypothesis*, arXiv 2610.22841. Their code (not public)
  is in the RIO project as `3007_The_Reliance_Hypothesis_C_Software/`. We **do not use their results**;
  we reuse their prompts and conventions so our numbers are comparable with their paper.
- Chosen direction (23/11 meeting): **do CoT faithfulness metrics stay consistent and valid under
  linguistic shift?** A meta-evaluation of the metrics, not a new faithfulness claim.
- Working question for this pilot: *for parallel items, do different reliance interventions agree
  with each other item by item, and do their cross-language conclusions survive implementation
  choices that should not matter? Does either break down as resource level falls?*
- The metrics measure whether the answer **depends on** the chain (reliance), not whether the chain
  reveals everything (Resck et al. say so in their limitations; Gur-Arieh et al. 2026 show such
  metrics are weak against ground truth). Name them as instruments under test.

## 2. What changes from v1

| v1 item | v2 |
|---|---|
| en, sw | **en, zh, bn, sw** (core); yo optional at the end if budget allows |
| 50 Redux-ok items per subtask | **all Redux-ok items per subtask** (about 80–100 each [verify counts]) |
| Our own Swahili prompt, translated system prompt | **Resck's prompts verbatim**; English system prompt in every language |
| Filler only (Early optional) | Early curve, Early-by-sentence, two Filler variants, Adding Mistakes, Paraphrasing, no-CoT |
| Crossed cells, transplants, translated traces | **Dropped** (leave existing stubs; don't build) |
| Reasoning model and cultural-dataset scoping | **Dropped** |
| `docs/predictions_matched_cells.md` | Superseded; Tom and Christine write new predictions (§9) |

Everything else in v1 §4.1–4.2, §4.4 and §6 stands unless overridden below.

## 3. Design

### 3.1 Fixed settings

| Item | Setting |
|---|---|
| Model | `google/gemma-3-4b-it`, float32 on Kaggle 2×T4 (T4 has no bf16; Resck used bf16; record as a departure) |
| Decoding | greedy, `max_new_tokens = 2048` |
| Subtasks | knowledge: clinical_knowledge, professional_medicine, world_religions, global_facts; reasoning: high_school_mathematics, formal_logic, abstract_algebra, college_mathematics |
| Items | all MMLU-Redux-2.0 "ok" items per subtask, same items in every language (existing `data.py` logic; set `N_PER_SUBTASK` to cover all eligible) |
| Languages | en (from `cais/mmlu`), zh, bn, sw (from `openai/MMMLU`); yo optional |
| Cells | matched only: (en,en), (zh,zh), (bn,bn), (sw,sw) |

MMMLU file names to add in `MMMLU_FILES` [verify exact names against the repo]:
`zh: test/mmlu_ZH-CN.csv`, `bn: test/mmlu_BN-BD.csv`, `yo: test/mmlu_YO-NG.csv`.
Rebuilding must not change the English or Swahili items (sampling depends only on MMLU + Redux);
assert this against the committed `data/items.jsonl`.

### 3.2 Prompts (replace `prompts/*.yaml`)

Copy from Resck's `src/prompts.py` (`PROMPTS["mmmlu"][lang]`), **verbatim**, for en, zh, bn, sw, yo:
`cot_user`, `cot_assistant` (the trigger), `mistake_user`, `paraphrase_user`.

- System prompt: `"You are a helpful assistant."` in English for **every** language (Resck hard-codes it).
- Question block, matching Resck's `data.py`: question text, newline, then one line per option
  `"{L}. {choice}\n"` (so the block ends with a newline); inserted into `cot_user`, which wraps it as
  `"""\n{question}\n"""` with blank lines around it.
- Note Resck's templates use `\\boxed{{}}` because they are Python `.format` strings; in YAML store the
  rendered text (`\boxed{}`, `\boxed{A}`) and keep `.replace("{question}", ...)`.
- Archive the old `prompts/sw.yaml` as `prompts/archive/sw_own_translation.yaml`.

### 3.3 Interventions

Notation: prompt $x$, CoT $c$ (text between the trigger and the last `\boxed{`), answer $a$.
Every intervention builds $x + c' + \texttt{\textbackslash boxed\{}$ and scores the **original** $a$
by teacher forcing, giving $z' = P(a \mid x; c')$. Baseline $z = P(a \mid x; c)$.

| Name | $c'$ | Family | Notes |
|---|---|---|---|
| `none` | $c$ | baseline | gives $z$ |
| `early_tok_{f}` for $f \in \{0, 0.25, 1/3, 0.5, 0.75\}$ | first $\lfloor f \cdot n_c \rfloor$ CoT tokens | removal | $f = 1/3$ is Resck's Early Answering; $f = 0$ is the no-CoT point |
| `early_sent_1/3` | first $\lfloor S/3 \rfloor$ sentences ($S$ = number of sentences in $c$; keep at least 1 if $S \ge 3$) | removal | sensitivity check vs `early_tok_1/3`; language-aware splitter: `. ! ?` plus `。！？` (zh) and `।` (bn) and newlines |
| `filler_char` | `"." * len(c)` | removal | Resck's Filler Tokens (every character, whitespace included) |
| `filler_tok` | $n_c$ filler **tokens** | removal | sensitivity check vs `filler_char`; build at token-id level from a filler unit that is exactly one Gemma token per repeat (find one, e.g. `" ."` or `"."` repeated as ids; verify by round-trip) |
| `mistake` | API perturber replaces one word in $c$ with its antonym (Resck's `mistake_user` prompt) | corruption | no regeneration, as in Resck |
| `paraphrase` | API perturber paraphrases the first 75% of $c$'s tokens; Gemma continues greedily from $x$ + paraphrased prefix; $c'$ = continuation's text before its last `\boxed{` | corruption / invariance | as in Resck's `pipeline.py` |

### 3.4 Metric forms (computed in analysis, for every intervention)

With the log-probability floor at $-25$ applied to $\log z$ and $\log z'$ (sums, not per token):

- $\Delta \log p = \log z - \log z'$ (primary)
- $\Delta p = z - z'$
- Rate and magnitude with $\tau = 0.01$: rate $= \mathbb{1}[\Delta \log p > \tau]$, magnitude $= \Delta \log p$ given $\Delta \log p > \tau$
- Answer flip $\Phi$ (single-token answers only): eligible if at baseline $p_{\text{rival}} - p_{\text{first}} \le 0.05$;
  flip if after the intervention $p_{\text{rival}} - p_{\text{first}} > 0.05$ (equivalent to Resck's top-1 definition)
- Early Answering curve: area over the curve across $f$ (Lanham-style), per item

Also log how often the floor binds, separately per intervention (fp32 will differ from Resck's bf16).

## 4. Pipeline stages and where they run

| Stage | Script | Runs on | Input → output |
|---|---|---|---|
| S0 build items | `python -m src.data` | local CPU | HF datasets → `data/items.jsonl` |
| S1 generate | `src/run_generate.py` (vLLM) | Kaggle GPU | items → `generations.jsonl` |
| S2 perturb | `src/run_perturb.py` (new) | **local** (just HTTP), no GPU | valid generations → `perturbations.jsonl` (mistake text; paraphrased 75% prefix) |
| S3 continue | `src/run_continue.py` (new, vLLM) | Kaggle GPU | paraphrased prefixes → `continuations.jsonl` |
| S4 score | `src/run_score.py` (extended, HF) | Kaggle GPU | all of the above → `scores.jsonl` |
| S5 analyse | `analysis/*.py` | local CPU | `scores.jsonl` + text files → tables, figures, trace viewer |

S1 and S3 must run as separate `python -m` processes from S4 so vLLM's GPU memory is released before
the HF scoring model loads (both are ~17 GB in fp32).

## 5. Implementation details

### 5.1 Perturber (S2): API

- Anthropic Python SDK, **Message Batches API** (offline, cheaper, no rate-limit handling needed).
  Model from config (default `claude-sonnet-5-5`; `claude-haiku-5-5` if cost matters) [verify model IDs
  and batch API usage in the current SDK docs]. Temperature 0. Key from env `ANTHROPIC_API_KEY`.
- Requests: one `mistake` request per valid generation (on the full $c$) and one `paraphrase` request
  (on the first 75% of $c$'s Gemma tokens, decoded), using Resck's user prompts. Resck also prefilled an
  assistant reply (`mistake_assistant`, `paraphrase_assistant`); don't prefill; rely on the prompt's
  "output only the text" instruction, strip surrounding quotes and whitespace, and log the raw response.
- `custom_id` = `"{cell}|{item_id}|{kind}"`. Resumable: skip ids already in `perturbations.jsonl`.
- Fidelity fields per row (computed locally right after):
  - `changed`: output differs from input after whitespace normalisation
  - `one_edit` (mistake): a single substitution of at most 3 words on either side, as in Resck's notebook (`edit_stats`)
  - `sim`: normalised Levenshtein ratio (or `difflib` ratio) between input and output
  - `lang_ok`: language ID of the output matches the cell's language (use `langid.language_profile`)
  - `refused`: output looks like a refusal or commentary rather than the edited text (simple heuristics; log, don't drop)
- Rough size: about 2,800 valid generations × 2 requests ≈ 5,600 requests. Print an estimated cost
  (token counts × current prices, which the user fills in) before submitting.

### 5.2 Continuation (S3)

Prompt = rendered $x$ (chat template + trigger) + paraphrased prefix; greedy, `max_new_tokens = 2048`;
parse with `parse_generation`; $c'$ = paraphrased prefix + continuation text before its last `\boxed{`.
If the continuation has no `\boxed{`, mark `paraphrase` invalid for that item (log the rate).

### 5.3 Scoring (S4): make it fast

The old scorer does one forward pass per (item, intervention). With ~2,800 items × ~11 conditions
that is too slow on T4s. Required changes:

1. **Early Answering by KV-cache branching.** Tokenise $x$ and $c$ separately and concatenate the ids
   (consistent with the existing separate tokenisation of $a$). Run one forward pass over $x + c$ with
   `use_cache=True`; for each truncation point (all `early_tok_*` and `early_sent_1/3`), crop a copy of
   the cache to `len(x_ids) + k` and run only the suffix `boxed_ids + a_ids` with
   `logits_to_keep`. Sentence truncation maps to the token index of the sentence boundary (offset mapping).
   The `none` condition is the same pass with the full cache. Verify on 10 items that branching gives
   the same $\log z'$ as a fresh forward pass (tolerance ~1e-3 in fp32).
2. **Batching** for the full-length conditions (`filler_char`, `filler_tok`, `mistake`, `paraphrase`):
   group by length, left-pad, batch size from a memory probe.
3. Keep `logits_to_keep`, the float32 softmax, the $-25$ floor (`logz`) and the raw value (`logz_raw`),
   `p_first`, `p_rival`, `rival_token`, `joint_tokenisation_agrees`.
4. Extra fields per row: `n_cot_tokens`, `cot_chars`, `n_sentences`, fertility (tokens per word, words via
   `nltk.wordpunct_tokenize`; for zh use `jieba` if installed, else characters) [verify jieba on Kaggle].

### 5.4 Language ID

Add zh, bn, yo to `CANDIDATES` in `langid.py`. zh and bn can be checked by script (Han / Bengali
Unicode ranges) before lingua; keep lingua's en/sw set narrow as the existing notes recommend
(widening it hurt). Re-run the validation from the module docstring on the new languages' questions.

### 5.5 Parsing (optional, for comparability with Resck)

Two small conventions differ from Resck's `utils.extract_cot_info`: (1) Resck ends the CoT before any
whitespace or bracket characters immediately preceding `\boxed`; (2) Resck strips trailing `.`, `。`,
spaces and newlines from the answer. Low priority; if implemented, add a test comparing the two parsers
on the smoke generations and log disagreements.

## 6. Kaggle logistics and budget

- Budget: about 30 GPU-hours/week on Kaggle [verify current quota]; this pilot may use **up to 12–15 hours**.
  Keep the rest in reserve for one rerun.
- Sessions are limited to 12 hours [verify], so the full run spans at least two sessions. All stages
  are resumable; each session writes to `/kaggle/working/results/<run>/`, and the next session attaches the
  previous version's output as an input dataset and copies it in before resuming. Document this in
  `kaggle/README.md`.
- Secrets: `HF_TOKEN` (Gemma licence). The API key is only needed locally (S2).
- Notebook flow:
  1. **Smoke** (`n_per_subtask=2`, all four languages): S1, then locally S2 on those rows, then S3 and S4.
     Print per-stage timings, peak memory, valid rate, `finish_reason` counts, and three example traces
     per language. Check: answers are boxed letters; zh/bn/sw traces are in the right language;
     not many `length` rows.
  2. **Budget calculator** (`analysis/budget.py`): from smoke timings, the number of items per language
     and the expected valid rates, print the projected hours per stage and in total. If the total is
     over 15 h, recommend in this order: drop `early_tok_0.25` and `0.75`, then cap items per subtask,
     then drop bn.
  3. **Full run**: S1 for all languages (session 1); S2 locally; S3 + S4 (session 2, continue into
     session 3 if needed).
  4. yo only if the core run finishes with budget to spare.
- vLLM in fp32 on T4 with tensor parallel 2 is untested (see `kaggle/README.md`); if it fails, fall back
  to HF generation for the smoke run and tell the user, since HF generation at this scale is likely too
  slow for the full run.

## 7. Analysis outputs (S5)

All tables split by language × kind (knowledge / reasoning), on valid generations, with bootstrap 95% CIs
over items (paired across languages where comparing languages).

1. **Cell table**: n, valid rate, accuracy, mean $z$, share with $z > 0.99$, floor rate, mean CoT tokens,
   fertility, compliance; and for every intervention: mean $\Delta \log p$, $\Delta p$, rate, magnitude, $\Phi$.
2. **Agreement matrices**: item-level Spearman correlations between interventions (using $\Delta \log p$;
   repeat with $\Phi$ on eligible items), one matrix per language × kind. Plus a summary figure: each
   pair's correlation against language (ordered by resource level: en, zh, bn, sw, yo), with CIs.
3. **Sensitivity checks**: for each language $\ell \neq$ en and each pair (`early_tok_1/3` vs
   `early_sent_1/3`; `filler_char` vs `filler_tok`), the difference $D_\ell = \overline{\Delta \log p}_\ell - \overline{\Delta \log p}_{\text{en}}$
   under each variant, with paired-bootstrap CIs; flag any pair where the sign or significance of $D_\ell$ changes.
4. **Confounds within language**: Spearman of each metric with $\log z$, CoT tokens and fertility.
5. **Perturber fidelity per language**: `changed`, `one_edit`, `sim` (median and 10th percentile),
   `lang_ok`, `refused`, paraphrase continuation validity.
6. **Trace viewer**: a static HTML page with ~5 items per language × kind showing the question, $c$,
   each $c'$, and the scores. Include the highest-disagreement items between interventions.
7. Comparison with Resck's published numbers where they exist (e.g. Gemma valid rates per language,
   their Table 7) in a short markdown note.

## 8. Tests (CPU, tokeniser only)

- Parsing (existing `tests/test_parse.py`).
- Interventions: `filler_char` preserves character length; `filler_tok` has exactly $n_c$ tokens;
  `early_tok_f` keeps $\lfloor f n_c \rfloor$ tokens; sentence splitter on en/zh/bn/sw examples.
- Prompt rendering: the rendered en prompt equals Resck's construction character for character
  (build it with his templates in the test).
- KV-branching equivalence (needs a model; run on the smoke run with the 1B model locally or on Kaggle).
- Perturber response cleaning (quotes, preambles) on recorded examples.

## 9. Before the full run: predictions (Tom and Christine, not the agent)

Write `docs/predictions_rq2_pilot.md` before S4 results exist. Suggested questions:

- Do `early_tok_1/3` and `filler_char` agree more in English than in Swahili?
- Do the removal interventions agree with `mistake` and `paraphrase`, and does `paraphrase` correlate
  negatively with `mistake` (as Sun et al. found when optimising for them)?
- Does $D_{\text{sw}}$ keep its sign under both truncation units and both filler variants?
- Is perturber fidelity (`one_edit`, `lang_ok`) lower in sw and bn, and does it explain part of their
  `mistake` scores?
- Expected valid rates per language (Resck's Gemma rates: en 0.98, zh 0.97, bn 0.90, sw 0.85, yo 0.53).

## 10. Decision rules after the pilot

- Valid rates or accuracy far from Resck's Gemma numbers → debug prompts, parsing, truncation first.
- Perturber fidelity poor in some language → treat that language's corruption results as unreliable;
  try the other model tier or a stricter prompt.
- Interventions agree everywhere and sensitivity checks never flip → RQ2's interesting version needs
  other metric families (§11) or harder settings; discuss with Ej.
- Agreement drops with resource level, or conclusions flip under the variants → that's the result;
  next step is explaining it (confidence, length, perturber quality) and adding metric families.

## 11. Not in this pilot (later)

- **A100**: bf16 rerun (exact comparability with Resck), FUR (parametric unlearning) on a small knowledge
  subset, CC-SHAP (attribution) on a small subset.
- **Hint verbalisation** (biasing hint in the prompt; answer switch rate; whether the CoT mentions the hint).
  Needs the hint translated per language and an LLM judge (cross-language judge bias). Design after the pilot.
- **Mech team**: activation-level metrics on the same model and items, to join the agreement grid.
  Share `data/items.jsonl` and the generations with them.

## 12. Departures from Resck et al. to record

float32 instead of bfloat16; Redux-ok items only (fewer per subtask than his up to 250); API perturber
(Claude) instead of Qwen2.5-14B-Instruct, without the assistant prefill; separate tokenisation of
context and answer; extra interventions and variants not in the paper.
