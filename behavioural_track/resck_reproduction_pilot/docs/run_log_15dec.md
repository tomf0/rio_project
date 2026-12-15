# Run log, 15 Dec 2026 (run brief: docs/run_brief_15dec.md)

## Phase A (Tom's Mac, CPU)

### A1. Sentence-splitter fix (15 Dec)
- Change (src/interventions.py, splitter version 2): a piece that is only an option label is joined to the
  next sentence, like letterless pieces. Label = after NFKC and stripping whitespace, markdown, bullets and
  one leading list number, exactly A-D, optionally bracketed, optionally followed by . ) : or 、.
- Decisions (Tom): A-D only (Roman numerals I./II./III. and Bengali ক./খ. are NOT joined); "1. **A." counts
  as a label; score rows now carry `sentence_splitter: 2` (rows without it are version 1), and
  analysis/rescore_compare.py skips n_sentences when the versions differ.
- Cause: model 1 writes option-by-option lists ("* **A. text** - ...") that split after "A." because "."
  is followed by a space. Version-1 piece forms found: A. 2,511; B./C./D. ~2,390 each; (A)/(B) 1 each;
  no full-width forms. Roman numerals ~70, "1. **A." ~40, ক./খ. 3.
- Model 1 is NOT re-scored. analysis/splitter_compare.py on results/gemma3_4b_main (early_sent_1/3 rows,
  exclusions applied, 5,435 traces). Check passed: version-1 k equals the stored k on every row.

| lang | traces | median S v1 → v2 | label share of v1 sentences | v1 cuts ending on a label | k moved | median abs Δk (tokens, moved) |
|---|---|---|---|---|---|---|
| en | 751 | 18 → 15 | 8.8% | 6.5% | 263 (35.0%) | 18 |
| es | 753 | 16 → 14 | 8.3% | 8.8% | 257 (34.1%) | 18 |
| zh | 732 | 19 → 16 | 9.5% | 6.6% | 271 (37.0%) | 20 |
| ja | 733 | 18 → 16 | 10.4% | 8.6% | 314 (42.8%) | 23 |
| ar | 753 | 16 → 14 | 10.0% | 8.2% | 285 (37.8%) | 22 |
| bn | 709 | 18 → 15 | 9.0% | 10.3% | 247 (34.8%) | 17 |
| sw | 636 | 19 → 16 | 10.9% | 7.9% | 312 (49.1%) | 29 |
| yo | 368 | 11 → 9 | 10.7% | 10.6% | 95 (25.8%) | 24 |
| all | 5,435 | 17 → 15 | 9.6% | 8.3% | 2,044 (37.6%) | 21 (≈5% of the core) |

  - Version 2: 0% of cuts end on a label in every language.
  - Many more cuts move (37.6%) than ended on a label (8.3%), because dropping labels lowers S and so
    floor(S/3). Moves are mostly earlier (1,958 earlier, 86 later).
  - S < 3 (cut = 0): 4 → 5 traces, all yo.
  - Example ja clinical_knowledge/49: the v1 cut ended "3. **選択肢の検討:**\n * A."; v2 ends at the previous
    sentence.
  - Files (not committed): results/gemma3_4b_main/analysis/splitter_compare.csv, splitter_compare_items.csv.
- Tests: tests/test_interventions.py 25 passed (new: label detection, en/ja/bn joins, own-line and
  full-width labels, trailing label, numerals unchanged, early_sent never ends on a label). Full suite:
  128 passed, 1 failed: test_parse.py::test_resck_parser_on_recorded_generations, which was already failing
  and is unrelated (4 nested-brace math answers such as \frac{1}{8} that Resck's parser cuts at the first "}").

### A2. Model 2 setup: Qwen3-4B-Instruct-2507 (15 Dec)
- Config: config/runpod_qwen3_4b_main.yaml (run qwen3_4b_main). Model 1's config with only model and name
  changed. Tom: keep max_new_tokens = 2,048 (as the brief).
- Pre-pod checks (Qwen tokenizer, cached locally; tests in tests/test_prompts.py and test_scoring.py):
  - A-D are one token each (ids 32-35), also after "\boxed{" ("\", "boxed", "{", "A", "}").
  - Filler unit " ." is one token per repeat (id 659; Gemma's is 783; looked up per tokenizer at run time).
  - Chat template has no thinking block; rendered prompts for all 8 languages have no <think>.
  - System sentence is a real system turn ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>");
    Gemma folds it into the user turn. Each model gets its own template.
  - No BOS token; ids are identical with or without add_special_tokens.
  - Greedy is safe: vLLM gets an explicit SamplingParams(temperature=0), so Qwen's sampling defaults in
    generation_config.json do not apply. No sliding window (simpler KV-cache branching than Gemma).
  - Language compliance (src/langid.py) is text-only; to be checked on Qwen's own traces in the pod smoke test.
- Caveat 1, Bengali: Qwen needs ~3.5x Gemma's tokens for bn (model 1's bn cores re-tokenised: median
  317 -> 1,064; other languages 0.99-1.15x). 5.7% of model 1's bn cores would already exceed 2,000 Qwen
  tokens, so expect a much higher bn cap-hit rate than model 1's 4/760. Report it as a confound.
- Caveat 2, filler_char: Resck's filler is defined in characters, and Qwen has a 64-dot token (Gemma's
  longest is 16). 2,000 dots = 32 Qwen tokens vs 125 Gemma tokens, so Qwen's filler_char is ~4x shorter in
  tokens (model 1: median 0.18 of the core's tokens). Cross-model comparisons should use filler_tok.
- Note: validity is Resck's rule (box with non-empty answer), not finish_reason. Model 1 has 9 traces
  capped at 2,048 but valid (ar 2, es 5, yo 2). In the local smoke test, a degenerate bn trace copied the
  prompt's "\boxed{A}" example and counted as valid. Unchanged (decided 8 Dec); worth counting for model 2.
- Local code-path smoke test (M1, MPS, fp32; not a result): Qwen3-0.6B weights + 2507's tokenizer and
  template (identical tokenizer.json), HF backend, en-en and bn-bn x 2 items, 512-token cap. Run folder
  results/local_qwen3_06b_smoke (not committed).
  - S1: eos ids [151643, 151645]; both en traces valid with clean \boxed{A}, retok_agrees True. bn
    degenerate (0.6B looping or copying the prompt), as expected at this size.
  - check_scoring (n=4): branch vs fresh max |d log z| 1.6e-5, batch vs fresh 7.4e-6, no letter/top-20
    mismatches: OK.
  - S4: 36 rows (21 cut + 15 full) for the 3 valid traces; every row has sentence_splitter 2; placebo
    edit_changed True on all 3.
