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
