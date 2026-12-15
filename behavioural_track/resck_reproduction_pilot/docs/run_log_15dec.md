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
- Tom's decisions on the A2 notes (15 Dec):
  1. Cap: at the pod smoke test, measure Qwen's cap-hit rate for bn, sw and yo on ~20 items each. If any
     is above ~15%, raise Qwen's max_new_tokens to 4,096 for ALL languages (max_model_len 6,144 -> 8,192).
     Report the numbers to Tom before the full run. (A token cap is not the same amount of text under two
     tokenizers, so matching the number does not match the cap.)
  2. Compare models on filler_tok, not filler_char. Log mean filler_char length in tokens per language for
     both models. Model 1 (scores.jsonl, exclusions applied; ratio = filler_char tokens / core tokens):

     | lang | n | filler_char tokens (mean) | core tokens (mean) | ratio (mean) |
     |---|---|---|---|---|
     | en | 751 | 92.5 | 412.0 | 0.242 |
     | es | 753 | 96.1 | 445.8 | 0.232 |
     | zh | 732 | 41.5 | 428.4 | 0.098 |
     | ja | 733 | 48.1 | 451.3 | 0.108 |
     | ar | 753 | 74.4 | 470.8 | 0.163 |
     | bn | 709 | 73.1 | 378.4 | 0.206 |
     | sw | 636 | 94.4 | 548.8 | 0.175 |
     | yo | 368 | 44.6 | 372.5 | 0.124 |

     Even within Gemma, filler_char's token length relative to the CoT varies 2.5x by language (zh/ja
     shortest). Model 2's row comes from the pod.
  3. Flag, don't silently keep: (a) capped-but-valid traces, reported per language and excluded from the
     headline tables; (b) traces that copy the prompt's format instruction or its \boxed{A} example,
     counted per language and model. Planned as task A2b (below).

### A2b. Capped-but-valid exclusion and copied-prompt flags (15 Dec)
- Tom: thresholds 30 characters (15 for zh/ja); capped-but-valid traces excluded in both models; copy flags
  are counts, never exclusions; yo copy-sensitivity rows in data_summary.
- analysis/common.py:
  - load() adds generations.capped_valid (valid and finish_reason == "length"). With exclude (default), their
    scores and continuations are dropped; their generation rows stay, so valid and cap-hit rates are unchanged.
    Model 1: 9 traces (es 5, ar 2, yo 2), 127 score rows, 9 continuations.
  - prompt_copy / add_copy_flags: copy_lcs (longest verbatim run of the prompt-language instruction paragraph
    in the generated text), copy_prompt (>= 30 characters, 15 for zh/ja), copy_box (valid, and the final
    \boxed{ starts inside the copied run or <= 40 characters after it).
- analysis/draft_tables.py: table (a) header row adds "<n> capped-but-valid excluded" where n > 0. Model 1's
  tables are not rebuilt yet (they still include the 9).
- analysis/data_summary.py: columns capped_valid, copy_prompt, copy_prompt_valid, copy_box per language, plus
  copy_sensitivity.csv (headline numbers per kind with and without copy-flagged valid traces).
- Model 1: copying is yo only: 57 traces copy (50 valid), 44 with the box right after the copy. Examples:
  professional_medicine/106 copies the whole instruction including "bii eyi: \boxed{A}", then answers
  \boxed{A} (gold D); abstract_algebra/82 re-copies "...(A, B, C, tabi D) sinu \boxed{}." then \boxed{D}
  (gold A); world_religions/121 ends with the instruction's last sentence, then \boxed{C} (correct).
- Model 1 yo sensitivity (all valid -> without copy-flagged): knowledge n 217 -> 182, reasoning 151 -> 136.
  acc 0.295 -> 0.291 / 0.364 -> 0.368; answer A 0.406 -> 0.412 / 0.344 -> 0.353. Mean dlogp_rn changes by
  <= 0.12 on every headline intervention (largest: early_tok_1/3 knowledge 2.31 -> 2.19, mistake_swap
  0.34 -> 0.40); raw early_tok_1/3 reasoning 5.59 -> 5.24. Copying does not drive yo's lean to A
  (copy traces answer A 34% vs 39% without, gold A 24% vs 22%).
- Tests: 3 new in tests/test_analysis.py. Full suite 140 passed, 1 failed (test_parse, already failing). It now
  also lists 2 Qwen3-0.6B smoke traces: the thinking model wrote "</think>" and then the trigger again,
  and Resck's parser starts the core after the LAST trigger, ours after the prompt's. Gemma never did this.
  For model 2 at the pod smoke test: count traces containing "</think>" or a repeated trigger.

### A3. Option reversal setup: gemma3_4b_reversed (15 Dec)
- Tom: generate all 760; flag the 8 option-referencing items as refers_to_options and leave them out of the
  reversal analysis only.
- src/data.py: reverse_options (every language's option contents reversed, labels kept, gold remapped),
  OPTION_MAP (old letter -> new letter of the same content; reversed: A<->D, B<->C), order_items,
  load_refers_to_options (data/refers_to_options.csv, 8 items with the option and the reason):
  - position: world_religions/129 and /154, global_facts/96 ("All of the above"), college_mathematics/49
    ("None of the above."), abstract_algebra/31 ("None of these", probably harmless)
  - labels: formal_logic/27 ("Both A and B"), college_mathematics/9 and /62 ("Neither (a) nor (b)",
    "Both (a) and (b)")
- src/config.py: option_order ("original" default | "reversed"). src/run_generate.py applies it and writes
  option_order, option_map, gold_original and refers_to_options on every row (original runs too: identity map).
- config/runpod_gemma3_4b_reversed.yaml: model 1's settings, cells en/ja/bn/sw, none + the brief's 11
  interventions (no API perturbations, so S2/S3 have nothing to do), splitter version 2.
- Checks (tests/test_reversal.py, 6 tests): the map is its own inverse; reversing twice gives the item back; in
  every language the gold content sits under the new gold letter; for all 760 items x en/ja/bn/sw the user
  message differs from the original ONLY in the four option lines (question, instructions and the \boxed{A}
  example unchanged); run_generate end to end with a fake model writes the reversed prompts and the new fields.
  Full suite: 148 passed, 1 failed (test_parse, as before).
- Not yet: analysis/trace_viewer.py shows options from data/items.jsonl (original order); for this run it would
  display the wrong order. Display only; fix before using the viewer on gemma3_4b_reversed.
- Pod estimate: about half of model 1's generation plus its non-API scoring, ~2-2.5 A40 hours (~$1.4).

### A4. Format-example re-score setup: gemma3_4b_exampleB/C/D (15 Dec)
- Tom: option 1, all three letters in full (none, early_tok_0, early_tok_0.25, early_tok_1/3, filler_tok).
- Every language's cot_user holds "\boxed{A}" exactly once, the format example ("like this: \boxed{A}",
  "像这样：\boxed{A}", "bii eyi: \boxed{A}", ...); the letter list "(A, B, C, or D)" is not touched.
- Checked on all 6,080 model 1 generations: the stored prompt equals the prompt rebuilt from items + templates
  (8/8 languages, 760/760 each), and with example B, C or D the Gemma token ids differ in exactly ONE position
  (A -> B/C/D), same length, in every language.
- src/prompts.py: load_template / build_messages / build_prompt take example="A" (only the example letter
  changes; error unless it occurs exactly once). src/make_prompt_variant.py writes results/<run>/generations.jsonl
  = the source rows with the new prompt + prompt_example, cot_prompt_example "A", source_run; it re-checks both
  conditions on every row and writes all or nothing. Configs runpod_gemma3_4b_example{B,C,D}.yaml.
- Caveat (in every row): the CoTs were generated under the \boxed{A} prompt; only the scoring prompt changes.
- Estimate from model 1's timings: 0.72 h (cut points: one full pass per trace) + 0.45 h (filler_tok) per letter,
  ~3.5 A40 h (~$2.10) for all three.
- Tests: 8 in test_prompts.py (one per language), 5 in tests/test_prompt_variant.py.

### A5. Regeneration placebo setup: gemma3_4b_regen_placebo (15 Dec)
- New intervention regen_placebo (EXTERNAL, like paraphrase): the SAME first-75% prefix that the paraphrase
  request is made from (run_perturb.request_texts), with the whitespace placebo edit (placebo_text: runs of blank
  lines -> one line break) instead of a rewrite; Gemma continues greedily (S3, vLLM fp32); scored as paraphrase is.
  It separates "the model regenerated the rest" from "the content was rewritten".
- src/run_continue.py: continuation rows carry kind (rows without one are paraphrase); resume keys are
  (cell, item, kind). A prefix the edit leaves unchanged (no blank line in it) is not continued: written as an
  invalid row, invalid_reason "edit unchanged", counted per language in the log. No API calls.
- src/run_score.py external_texts reads the continuation's kind; analysis/common.load's perturb exclusion too.
- Run folder: plain copy of model 1's generations (make_prompt_variant ... A, zero tokens changed, checked).
- Test: tests/test_continue.py::test_regen_placebo_continues_the_edited_prefix (fake backend).

### A6. Christine's traces: christine_bf16 (15 Dec)
- src/christine_adapter.py converts partner_kit_v3 (2,800 CoTs, 400 per language, en es zh ja ar bn yo; no sw) to
  our generations.jsonl; her data only, her code is never run. Kit unzipped locally to
  rio_project/sandbox/partner_kit_v3_unzipped (git-ignored).
- Checks on the real kit, all pass: 2,800/2,800 ids map (offsets per subject), questions, options and gold
  letters equal data/items.jsonl; "<bos>" + her cot_prompt equals our prompt (token-identical) 2,800/2,800; for
  every trace valid by our rule her box_prefix equals our scoring text (lead + core + trail + "\boxed{").
- Validity agreement 2,798/2,800: ar high_school_mathematics/4450 (\frac{161}{6}, capped: excluded anyway) and
  yo clinical_knowledge/569 ("None of the above", a non-letter answer). 6 core-text mismatches, all on invalid
  traces (a trailing "("). Her cap is 1,024 tokens: yo capped 198/400; 1 capped-but-valid trace by our rule.
  560 unlearning targets (80 per language) kept as unlearn_target.
- Config runpod_christine_bf16.yaml: bfloat16 (her README), 7 cells, all 13 interventions, Haiku perturbations.
- Tests: tests/test_christine_adapter.py (synthetic kit, 4 tests).

### A7. Length-matched filler: gemma3_4b_match13 (15 Dec)
- New FULL intervention filler_tok_match13 = tok(lead) + k x FILLER_UNIT, k = the core tokens early_tok_1/3 keeps
  for that trace: filler of exactly the cut's length with no content. early_tok_1/3 is re-scored in the same run
  so the pair shares one scoring pass.
- Run folder: plain copy of model 1's generations (make_prompt_variant ... A). Config runpod_gemma3_4b_match13.yaml.
- Test: tests/test_interventions.py::test_filler_tok_match13_has_the_cut_length (ids = lead + [783] x k).

### Phase B order (Tom, 15 Dec)
smoke tests -> A7 match13 -> A6 christine_bf16 -> A3 reversed -> A2 Qwen3-4B -> A4 example B/C/D -> A5
regen_placebo, all unsupervised under scripts/run_overnight.sh (brief, Phase B). (A6 moved from sixth to third by
Tom, 15 Dec.)

### Overnight script: scripts/run_overnight.sh (15 Dec, before the pod)
- `--check` preflight (foreground; keys checked for presence only), `--start` (preflight, then itself as `--run` under
  setsid + nohup), `--run`. Results in $OUT/results (OUT default /workspace/tom/overnight_15dec; src/config.py
  RESULTS_DIR from RIO_RESULTS_DIR; also make_prompt_variant, christine_adapter, make_subset), logs in $OUT/logs.
- Smoke tests first (2 valid traces per language; copied runs from analysis.overnight_checks subset; reversed: 8 items
  per language; Qwen: 24 items per language at 2,048 -> cap-hit report, then 2 per language scored), each with a time
  limit (1 h; Qwen 1.5 h). A failed smoke test skips its job (exampleC/D share exampleB's). Jobs then run in Tom's
  order through scripts/run_pipeline.sh (new: SKIP_S1=1 for copied runs; exit 2 if the scoring check fails, 1 if a
  scoring or S3 stage fails), each with a time limit min(budget, time left before the hard stop - 0.4 h).
- Stops: EXIT trap, watchdog (no log written for 45 min), hard stop 22 h after launch; each writes SUMMARY.md (once)
  then `runpodctl pod stop $RUNPOD_POD_ID` (fallbacks: old `runpodctl stop pod`, REST v2 with the pod's own key).
  SUMMARY.md is rewritten after every job: statuses, Qwen smoke-test cap-hit rates, per-job headline counts, sha256 of every
  result file. ALL_DONE marker when every job has been tried. A relaunch keeps finished jobs and retries the rest.
- Tested on the Mac (tests/test_overnight.py, /bin/bash 3.2, DRY_RUN=1 prints the stop): EXIT trap with a job that
  errors and one whose smoke test fails (both skipped and logged, the run continues); watchdog on a silent job (stops
  in ~4 s with WATCHDOG_S=3, names the job in SUMMARY.md, starts nothing after); hard stop; not enough time left;
  relaunch; the real stop command with a fake runpodctl (new syntax, and fallback to the old one). The CPU steps of
  the smoke tests (subset, variants A/B, kit unzip + adapter, config overrides) ran on the Mac with the script's
  arguments into a scratch folder.
- Cap rule caveat: at 2,048 model 1 itself hit the cap in sw 15.5% and yo 51.6% (mostly repetition loops); model 1's
  texts re-tokenised for Qwen reach 2,048 in bn 44/760, sw 118, yo 324. So the > 15% rule is likely to fire on yo
  loops rather than bn length. Implemented as Tom specified; flagged to Tom.
- Tom (15 Dec): drop the cap rule. Qwen runs at max_new_tokens 2,048, the same as Gemma, whatever the smoke test
  shows. `overnight_checks cap` now only reports the cap-hit rate per language (smoke test, in SUMMARY.md); the full
  run's per-language cap-hit is in the qwen job's headline table. Qwen estimate: ~8.5 h (the 4,096 branch is gone).
- regen_placebo coverage on model 1: 5,066 / 5,452 uncapped valid traces have a prefix the edit changes
  (en 627/751, es 675/749, zh 725/740, ja 706/734, ar 700/752, bn 703/718, sw 602/642, yo 328/366).
- tests/test_parse.py: the recorded-generations comparison now counts the two documented differences (nested braces:
  4; trigger written again: 2, Qwen3-0.6B smoke rows) and fails on anything else. Full suite: 181 passed.

Estimates (A40 at $0.59/h; scaled from model 1's stage times: generation 1.38 h, cut scoring 0.93 h, filler and
placebo scoring 2.27 h, S3 0.66 h, perturbation scoring 0.94 h; Qwen tokens x1.24 overall, bn x3.0):

| step | hours | pod $ | API $ |
|---|---|---|---|
| setup by hand (venv, installs, model downloads) | 0.3 | 0.18 | |
| smoke tests (6) incl. Qwen cap check | 0.8 | 0.47 | |
| A7 match13 | 1.0 | 0.59 | |
| A6 christine_bf16 (bf16, 2,800 traces, cap 1,024) | 1.5 | 0.89 | ~0.6 |
| A3 reversed (en ja bn sw) | 2.3 | 1.36 | |
| A2 qwen3_4b_main (2,048; Qwen's verbosity unknown; job budget 14 h) | ~8.5 | ~5.0 | ~2 |
| A4 exampleB/C/D (1.4 h each) | 4.2 | 2.48 | |
| A5 regen_placebo (5,066 continuations) | 1.3 | 0.77 | |
| total | ~20 (hard stop: 22 h) | ~11.8 | ~2.6 |

If Qwen runs long, the hard stop cuts the last jobs (A5, then A4's example D, C, B): they are resumable in a short
second session.
