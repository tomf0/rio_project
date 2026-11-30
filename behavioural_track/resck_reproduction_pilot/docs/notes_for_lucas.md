# Questions for Lucas Resck (meeting Mon 2026-11-23) and our departures from the paper

## Questions (implementation details the paper leaves open)

1. **Gemma-only numbers.** Could we have Gemma-3-4B's per-(subtask, language) cell means for
   Filler Tokens (Δlog p, rate, magnitude, Φ), accuracy and mean z, at least for en and sw?
2. **Sign of the reasoning slopes.** Tables 9/15/16 print every β^R negative, but the text says
   the Early Answering reasoning slope is positive, and the K-R column does not equal K minus R
   (e.g. Filler Δlog p: -0.15, -0.08, printed K-R -0.23). Which is right?
3. **Swahili prompt.** Their translated system prompt, user prompt and trigger for Swahili
   (and who/what translated them).
4. **Option layout.** How the four options appear inside `"""{question}"""` (we use
   `A. ...` on separate lines after the question).
5. **Filler Tokens.** Is *every* character replaced by "." (spaces and newlines too), or are
   whitespace/newlines kept?
6. **Answer scoring.** Is the closing `}` included in the answer tokens? Is the answer
   re-appended as `\boxed{` + a? Are context and answer tokenised jointly or separately?
7. **Log-prob floor.** Is the -25 floor applied to log z (the sum) or to each token?
8. **Seed and item IDs.** Which items were sampled (or the seed)?
9. Code release?
10. The plan's open questions: have they varied trace language or transplanted traces; how
    would they separate trace-language effects from translation behaviour and trace quality;
    which extension do they think adds most?

## Departures (as built, 2026-11-20)

| Paper | Us | Why |
|---|---|---|
| bfloat16 | float32 | Kaggle T4 has no bf16; vLLM refuses Gemma 3 in fp16 |
| up to 250 items per subtask, unfiltered | 50 per subtask, MMLU-Redux-2.0 "ok" items only | compute; vetted items |
| their Swahili prompt | our provisional translation (`prompts/sw.yaml`) | not published; rerun if theirs differs |
| 8 languages, 4 models | en, sw; Gemma only | pilot scope |
| p-values by permuting languages | bootstrap CIs over items, paired sw-en | only two languages |
| answer tokenisation: not stated | context and answer tokenised separately (identical answer tokens for z and z'); joint-tokenisation agreement logged | see `src/score.py` |

## New questions (2026-11-29, after reading their code)

11. **Double BOS.** `models.generate_text` tokenises the chat-template string, which already starts
    with `<bos>`, with the default `add_special_tokens=True`, so Gemma saw `<bos><bos>` in every
    generation (checked: the tokenizer gives `[2, 2, ...]`); scoring re-tokenises the decoded text,
    so it has two as well. Intended? We use one (decided 2026-11-29).
12. **Paraphrase continuations without a box** are scored in `pipeline.py` (the original answer is
    appended anyway). We mark them invalid and report the rate. Does it matter in their data?

## Departures in v2 (PILOT_PLAN_v2, as built from 2026-11-29)

The v1 table above stands except where a row below replaces it. Prompts are now theirs, verbatim
(their `src/prompts.py`), with their question layout; that v1 departure is gone.

| Theirs | Ours | Why |
|---|---|---|
| bfloat16 | float32 (Kaggle 2xT4) | T4 has no bf16; vLLM refuses Gemma 3 in fp16 |
| `<bos><bos>` (see question 11) | one `<bos>` | the chat template already adds it |
| up to 250 random items per subtask, seed 42 | all 760 MMLU-Redux-2.0 "ok" items (87-100 per subtask) | vetted items, same set in every language |
| 8 languages, 4 models | en, zh, bn, sw (yo if budget allows); Gemma only | pilot scope |
| perturber Qwen2.5-14B-Instruct, assistant prefill (`mistake_assistant`, `paraphrase_assistant`), greedy | Claude `claude-haiku-5-5` via the Batches API; no prefill (rejected by the API), so a "Here is ...:" first line is stripped by heuristics and logged; default sampling (temperature cannot be set), thinking off; system prompt and newline escaping as theirs | no GPU for a 14B model next to the 4B on Kaggle |
| answer and context tokenised jointly | context pieces (prompt, lead + CoT, trail + `\boxed{`) and answer tokenised separately; joint agreement logged | the answer tokens are identical for z and every z' |
| Early Answering: decode the kept tokens, re-tokenise the whole text | keep the token ids (no re-tokenisation) | lets all cut points share one KV cache; same text as theirs (tested) |
| paraphrase continuation with no `\boxed{` still scored | marked invalid, rate reported | PILOT_PLAN_v2 5.2 |
| answer stripped of trailing `.` `。` and whitespace; `\boxed{...}` matched up to the first `}` | answer kept as generated; nested braces matched | rare for Gemma (`\boxed{A}`); both parsers compared in tests and on our generations |
| Early Answering and Filler Tokens only (removal) | also an Early curve (f = 0, 1/4, 1/3, 1/2, 3/4), sentence-based Early (1/3 of sentences), token-count Filler (`" ."` x n_c), plus Adding Mistakes and Paraphrasing | PILOT_PLAN_v2 3.3: sensitivity checks |
| p-values by permuting languages | bootstrap CIs over items, paired across languages | per-item design |
| perturber output used as returned | output re-spelled to the input's Unicode code points wherever the two agree up to composition (`match_spelling`); `changed` compares NFC text | the perturber writes NFC, while Gemma writes Bengali য় both as U+09DF and as U+09AF U+09BC (even within one trace) and tokenises the two differently, so unedited words would become different tokens in c' (found in the S2 test: a bn "mistake" whose only differences were 9 such characters) |
| Adding Mistakes: the perturber rewrites the text with one word replaced by its antonym (`mistake_user`) | `mistake_swap`: Claude only names the word, its antonym and a short quote locating it (JSON, enforced by a schema; one English instruction naming the language); our code swaps that one occurrence (whole words except in Chinese, ignoring Unicode composition) and leaves the rest byte-identical. The Resck-prompt rows are kept as `mistake` | in the full run (2026-11-30) claude-haiku-5-5 returned 874 of 1,492 texts unchanged with your prompt and refused 15; a no-op 'mistake' would pull the intervention's effect towards 0. Question: did your Qwen perturber ever return the text unchanged, and did you filter on `edit_stats`? |

Same as theirs (checked in tests against their code): prompts and question layout character for
character; CoT boundaries (`extract_cot_info`: leading whitespace and the `[\s([{]` run before
`\boxed` are outside c); Filler Tokens = `"." * len(c)`; Early Answering keeps `len(ids) // 3`
tokens of c; perturber prompts and newline escaping; paraphrase on `int(0.75 n_c)` tokens; fidelity
statistics (`edit_stats`, `sim_norm`); fertility (jieba for zh, nltk wordpunct elsewhere).
