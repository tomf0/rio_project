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
