# Controls for the main runs (agreed 7 Dec 2026, Tom)

Source of truth for the scaled-up runs. Shared workspace (tables, pilot results):
https://claude.ai/artifact/XFAV8kdnZHEuCvKFxyQXUu
Christine still to check the parametric mapping (section 7) before Thu 10 Dec.

## Question (fixed scope)
Do CoT faithfulness metrics measure the same thing across languages, and how much of any
cross-language gap comes from measurement artefacts (format/scale, confidence/accuracy,
length/tokenisation, perturber quality, noise) rather than real differences in reliance?
Metrics: contextual/corruption (Tom), parametric FF-Hard/FF-Soft (Christine).
Not doing: more lit review, cultural direction, looped models, new metrics.

## Setup controls

1. **Languages:** en, es, zh, ja, ar, bn, sw, yo (Resck's eight). Resource level =
   log10 pretraining tokens, Resck's numbers: 12.5, 11.6, 11.4, 11.0, 10.8, 10.0, 7.5, 4.6.
   If compute is short, drop ja first, then es. Report the valid rate beside every yo number.
2. **Models:** google/gemma-3-4b-it now; Qwen/Qwen3-4B-Instruct-2507 (non-thinking) second.
   Instruct only, greedy, max_new_tokens 2048.
3. **Precision:** fp32 for generation (vLLM) and scoring (HF), as in the pilot.
4. **Sample size:** every Redux-ok item: 87-100 per subtask, 760 per language (N_PER_SUBTASK
   = None in src/data.py). Same items in every language. Floor if compute is short: 50 per subtask.
5. **Redux:** labels matched to English MMLU by normalised text (src/data.py match_redux);
   keep "ok" only, drop the rest from every language. MMMLU rows mapped to MMLU by position
   within subject; guards = row counts + answer letters agree on every row (src/data.py), and
   the 8 Dec row-alignment check (analysis/row_alignment.py, docs/row_alignment_notes.md):
   no row shifts. (item, language) pairs with a translation error or spreadsheet-damaged
   options are in data/exclusions.csv (32 pairs) and dropped by analysis/common.load().
6. **Truncation (early answering):** headline cuts by the evaluated model's tokens at 1/4, 1/3,
   1/2, 3/4 + curve area (Resck). Variant: first 1/3 of sentences.
   **Filler:** headline one dot per character (Resck). Variant: one dot per token.
   **Log-prob:** headline dlogp = log z - log z' (sum over answer tokens, fp32, floor -25),
   plus flip Phi and rate x magnitude (tau = 0.01). Control: renormalise over A-D.
7. **Parametric <-> contextual mapping (corrected 7 Dec, after reading Christine's code; still
   to agree with her):** Tutek's measures are on the DIRECT (no-CoT) answer, not on log p(a|x,c).
   Per unlearned step, with p_e = letter probabilities renormalised over A-D after epoch e
   (e = 0: before unlearning) and y = the initially predicted letter:
   - FF-Soft_step = p_0(y) - p_e(y), in PROBABILITY units (bounded, [-1, 1]); Tutek's code
     reports the mean and the max over epochs 1..5 (paper unclear), Christine also the final epoch.
   - FF-Hard_step = 1 if argmax_e != y at any epoch; FF-Hard per question = any step flips.
   - Not the same unit as dlogp: in table (a) FF-Soft sits in its own rows; it is comparable to
     the contextual metrics on the bounded dp = z - z' scale. Spearman rho in table (b) is
     rank-based, so units do not matter there.
   - Variant closer to the contextual metrics: the answer after the ORIGINAL CoT, scored with the
     unlearned weights (`orig_cot_answer_probs` in Christine's code), same conditioning as ours.
     Decide which goes in the tables (or both).
   - Open with Christine: per-item aggregation over steps (mean or max) and over epochs (final,
     mean or max); report the others as sensitivity checks.
   - Agreed in the 8 Dec 1:1 with Christine:
     - Both tracks use the SAME traces: chat template, Resck's prompts, English system sentence
       (departing from Tutek's raw "Human:/Assistant:" prompts). Whoever has CoTs first pushes
       them to GitHub.
     - Same items (data/items.jsonl, Redux-ok, shared item_id) and the same exclusions
       (data/exclusions.csv).
     - Languages: parametric uses Indonesian instead of Swahili for now (SaT cannot split
       Swahili), so contextual-vs-parametric comparisons cover the 7 shared languages. Revisit:
       Indonesian has no Resck prompts, no resource level and no contextual run.
     - Christine writes a justification for her FF choice (direct answer / answer after the
       original CoT; aggregation over steps and epochs) and gets critique before proceeding.
     - Sample size: parametric does as many items as the budget allows; contextual uses all 760.
       Contextual-vs-contextual pairs use every item, contextual-vs-parametric pairs the
       parametric subset.
8. **Valid items and pairing:** valid = non-empty CoT and non-empty answer in the last
   \boxed{} (Resck's definition, as in his Table 7; src/parse.py). The answer need not be a
   letter. Comparisons with English use items valid in both languages.
   - Letter-based metrics (dlogp_rn, flip_letter, flip_letter_m) use valid items whose answer is
     a letter only: the answer's first token is one of the bare A-D tokens (answer_letter in
     score.py; NaN otherwise). A full-width answer ("Ａ") counts as letter A for accuracy
     (to_letter applies NFKC) but its token is not an A-D token, so it is left out here too.
   - Diagnostic: report the share of valid items with a non-letter answer per language
     (pilot: 6 of 1,492 valid generations, e.g. "40", "没有", "Hakuna"; no full-width letters).
   (Updated 8 Dec, Tom.)
9. **Significance:** paired bootstrap over items (B = 10,000) for CIs; paired permutation for
   p-values; Holm within each table. Table (d): Resck's exact test over 8! relabellings.
   (Updated 9 Dec, Tom; analysis/significance.py:)
   - Random numbers: one stream per cell, np.random.default_rng([seed, crc32(cell key)]), seed 20261207
     for tests, 20261208 for the table CIs, so dropping rows in one cell cannot move another cell's p or CI.
   - Borderline cells: Holm p in [0.01, 0.10] after 20,000 permutations -> re-run with 100,000 (seed
     20261209), Holm re-applied; "borderline" if |p_holm - 0.05| <= 1.5 Monte Carlo SE. Reported as
     borderline ("~") in the tables; no larger runs.
   - Unusable perturbations are excluded per run (<run>/perturb_exclude.jsonl, with reason codes):
     API refusals, declined in text, single-character output, dropped reasoning, not meaning-preserving,
     and unchanged edits (an unchanged edit is not an intervention, as for the placebo). Comment-then-
     paraphrase outputs are flagged, not excluded (perturb_flag_clean_edits.jsonl).

## Artefact controls (agreed 7 Dec)
Logic: each artefact is a route by which a metric could differ across languages without
reliance differing. Prefer manipulations (change the artefact on purpose, hold reliance fixed)
to filters or regressions. Write the prediction down before looking.

| Artefact | Control | Needs from the run |
|---|---|---|
| Format / scale | Renormalise over A-D. Redefine Phi as "a different LETTER becomes top" (the pilot's Phi counts non-letter tokens such as "1", "}" as flips). | P(A..D) at the answer position (score.py) |
| Format / scale (fragility) | Placebo edit that should not change reliance. Decided 8 Dec: `placebo_format` = blank lines in the CoT collapsed to single line breaks (whitespace only; on the pilot traces it changes 97-100% of traces and a median 0.9-1.8% of tokens, similar in every language). No neutral-sentence placebo (would add content and need 8 checked translations). Traces with no blank line are unchanged (`edit_changed` = False) and excluded. Prediction: dlogp ~ 0 in every language. | `placebo_format` intervention, scoring only |
| Confidence / accuracy | Within-item stratification on no-reasoning confidence (renormalised log z at early_tok_0); correct-only as a check. Reported as MEDIATION (how much of the gap runs through knowledge), not as artefact. | Nothing new |
| Length / tokenisation | Filler dose-response: 0.5x, 1x, 2x the reasoning's token length; sentence cuts vs token cuts; second model's tokeniser as a natural experiment (does the gap follow tokens per word?). The dose curve uses only items scored at all three doses (paired): rows that do not fit go to skipped.jsonl, and they will be the longest traces (e.g. sw at 2x), reported per language x intervention. | `filler_tok_0.5`, `filler_tok_2` interventions, scoring only |
| Perturber quality | Sonnet 5.5 vs Haiku 5.5 on a SUBSET (cost): mistake_swap + paraphrase, Gemma only, 25 items per subtask (100 per kind) per language, same items in every language, fixed seed. About $8 with the Batch API. Fidelity (one_edit, lang_ok, sim) beside it. | Second perturbation batch |
| Perturber quality (optional) | Rule-based digit corruption in reasoning items (perturber quality equal by construction). Check whether Gemma writes Bengali numerals. | Only if budget allows |
| Noise | Reliability from adjacent cuts (early 1/4 vs 1/3) per language; range-restriction check (spread of each metric; rho on items off the floor/ceiling); disattenuated rho. | Nothing new |
| Generation failures | Headline tables again on items valid in all languages. | Nothing new |

Parametric artefacts (e.g. tokens per reasoning step) are Christine's rows in table (c).

Pilot evidence behind the format control: share of items whose top token in the box is NOT a
letter after the edit (en / zh / bn / sw): no reasoning 36/46/100/98%; first 1/3 of tokens
10/9/38/26%; filler per token 3/1/34/28%; full reasoning 0% everywhere.

## Results format and tables (agreed 7 Dec)
- Raw results stay at item level: every row carries item_id, subtask, kind, lang (and model,
  intervention). Christine's parametric results use the same keys. All tables are rebuilt from
  these files, so per-subject versions can be produced or hidden at reporting time.
- (a) metric x language (layout revised 9 Dec with Tom; analysis/draft_tables.py):
  - Headline: early_tok_1/3, filler_char, paraphrase, mistake_swap, placebo_format; each cell
    "raw | renormalised | flip" (mean [95% CI]; both numbers in every row, also where equal);
    flip = a different LETTER becomes top. "*" Holm-significant gap to English, "~" borderline.
  - First row per kind: valid rate and cap-hit rate (finish_reason == "length").
  - Appendix: all 13 interventions, with per-cell medians.
- (b) per-language Spearman rho (revised 9 Dec):
  - PRIMARY pairs, Holm: (early_tok_1/3, filler_char), (filler_char, filler_tok) and the parametric
    pair (early_tok_1/3, FF-Soft), computed once Christine's scores exist (analysis/significance.py is
    ready: her rows enter as intervention "ff_soft"). (early_tok_1/3, paraphrase) is NOT primary. The
    Holm family is the renormalised scores (dlogp_rn); raw dlogp is descriptive (appendix).
  - Each cell: rho_L, rho_en and rho_L - rho_en (signed) with its 95% CI and mark ("*", "~").
  - Descriptive pairs: (early_tok_0.25, early_tok_1/3), (early_tok_1/3, early_sent_1/3),
    (early_tok_1/3, paraphrase). (mistake_swap, paraphrase) is not in the table (mistake_swap barely
    moves any item); it stays in the long CSV with that note.
- (c) metric x control matrix (revised 9 Dec): rows = metric x kind x language; each column has
  its own formula and is filled only where it applies ("-" otherwise). D = paired gap to English.
  - Format (all rows): D_rn next to D_raw on the same items; share left = D_rn / D_raw only when
    the 95% CI of D_raw excludes 0, else "-"; "sign flip" when D_rn and D_raw have opposite signs;
    values above 1.00 (after rounding to 2 decimals) kept, footnoted "renormalising increases the gap".
  - Dose (filler_tok row): D_rn at 0.5x, 1x, 2x (items scored at all three doses), slope per
    doubling = (D_2x - D_0.5x) / 2. filler_char cells empty, footnoted: only scored at 1x.
  - Accuracy (all rows): D_rn on items both languages answer correctly (mediation, not artefact).
  - Perturber (paraphrase row): Sonnet minus Haiku D_rn on the shared subset.
  - Selection (all rows): D_rn on items valid in every language.
  - Letter bias (early-answering rows; analysis/letter_bias.py): calibrated D and kappa. kappa =
    Cohen's kappa between the top letter (A-D renormalised) after the cut and after the full CoT.
    Calibrated drop: the prior q = mean A-D distribution at early_tok_0 per language AND kind; BOTH
    the full-trace row and the cut row are divided by q and renormalised; drop on the original
    answer letter, log, floor -25 (definition decided 9 Dec, Tom).
  - Placebo is not a column: one pipeline-check row per kind and language, pass if
    |D_placebo_rn| <= 0.05. A kind x language that FAILS is marked "unreliable (placebo fail, <cap-hit>,
    <valid>)" in tables (a)-(c), numbers kept (model 1: yo reasoning). Footnotes: table_notes.md.
  - Agreement version (primary pairs x controls) and the noise controls (disattenuation, range)
    still to build.
- (d) slope on log10 tokens, subtask fixed effects, exact test over 8! relabellings.
- Main tables by knowledge vs reasoning; per-subject in the appendix if useful.

## To do on Tue 8 Dec, before the main runs
- [ ] score.py: at the first answer position (the logits predicting the token after "\boxed{"),
      for the baseline AND every intervention, save:
      (1) P(A), P(B), P(C), P(D) for the bare letter tokens, fp32 (letter_probs);
      (2) letter_mass = their sum (= 1 - format leak);
      (3) the top-20 tokens and probabilities (to see where leaked mass goes, e.g. digits,
          " A" with a space, Bengali or full-width letters; sum variants later if needed).
      Assert each letter is ONE token in the model's tokeniser (check Qwen too). Flip Phi is
      then "argmax over A-D changes". The pilot saved only p_first and the top rival token.
      Christine's parametric scoring saves the same fields.
- [ ] Re-score the 30 Nov pilot traces with this (no new generations): exact renormalised gaps
      for Ej's question; the 7 Dec bounds (analysis/renorm_bounds.py) could not settle it.
- [x] Row-alignment check, MMLU vs MMMLU, per language and subject: (1) digits, formulas and
      Latin-script names per row; (2) LaBSE nearest neighbour within subject = own row;
      (3) read the flagged rows by hand.
- [ ] Add es, ja, ar to MMMLU_FILES (src/data.py), prompts/ (Resck's verbatim) and langid.py;
      rebuild data/items.jsonl (check_unchanged guards the existing items).
- [ ] Add interventions: `placebo`, `filler_tok_0.5`, `filler_tok_2` (scoring only).
- [ ] Sonnet 5.5 perturbation subset (mistake_swap + paraphrase, 100 per kind per language,
      Gemma only). Run `run_perturb.py ... estimate` first; set perturb_max_usd.
- [ ] Move to the A100, smoke test, then model 1 on all eight languages.
