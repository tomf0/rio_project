# Row alignment, MMLU vs MMMLU (task 4, 8 Dec 2026)

Companion to `row_alignment_flags.csv`. Code: `analysis/row_alignment.py`
(`python -m analysis.row_alignment`; LaBSE embeddings are cached in `results/row_alignment/`).

## Question
MMMLU rows are matched to English MMLU by position within subject (`src/data.py`).
Is row *i* in each language really the same question as English row *i*?
The guard in `src/data.py` only checks row counts and answer letters, so a shift inside a
subject with matching letters would pass it.

## Method
All 1,404 rows of our 8 subjects, 7 languages vs English.
- **Digits:** digit strings in question + options, normalised across scripts (Arabic-Indic,
  Bengali, full-width). Flag if a run is missing or extra.
- **Latin tokens:** Latin-script words in non-Latin languages that are not in the English row.
- **LaBSE:** margin = $\cos(\text{own row}) - \max_{j \ne i} \cos(\text{row } j)$ within the
  subject. Margin $< 0$ means another English row is closer than the row's own.
- **Option damage:** spreadsheet damage, detected automatically (`option_damage`):
  fractions turned into dates (`1/2` → `2-Jan`), formulas evaluated
  (`-sqrt(34)` → `-5.830951895`), integers turned into floats (`45` → `45.0`).

Read by hand (column `review`):
- `A_misaligned`: every row with margin $< 0$ (91).
- `B_translation`: study items in the four reasoning subjects with a digit mismatch;
  bn and sw in full, 5 per other language (seed 20261208) (54).
- `C_low_margin`: the 15 lowest-margin rows per language (105).

## Results
- **No row shifts.** The longest run of consecutive LaBSE flags is 1 in every language.
  A shift would give long runs.
- **The 91 margin $< 0$ rows are all aligned.** They are near-duplicate MMLU templates
  (e.g. the same question with different numbers). Their digits match their own row in 12
  cases and the nearest other row in none.
- **Translation errors** (`verdict = translation_error`, 16 rows):
  - Excluded (8): zh formal_logic/37, ja formal_logic/80, ar high_school_mathematics/112,
    bn college_mathematics/26, /27, /99, yo college_mathematics/38, es global_facts/37.
    The `note` column says what changed.
  - Kept, damaged but answerable (8): bn abstract_algebra/4, college_mathematics/93, /95;
    zh high_school_mathematics/60, /79, college_mathematics/70 (the last two add information,
    a hint); ar high_school_mathematics/46; ja abstract_algebra/0.
- **Spreadsheet damage** (`verdict = data_damage`):
  - Dates: college_mathematics/4, 11, 23, 27, 47, 63, 92, 93 in zh, bn and sw, and bn
    high_school_mathematics/207. Excluded: the options no longer say the same thing.
  - Evaluated formulas: college_mathematics/66 in zh, bn, sw (plus bn high_school_mathematics/95,
    not a study item). Kept: the value is right.
  - ar integers as floats: 192 rows, 68 of them study items. Kept: the value is right.
- **False alarms** (113 read rows): numbers written as words, local time formats, unit
  conversions, crore (bn world_religions/53: 200 million = 20 কোটি is correct).

## Exclusions
`data/exclusions.csv`: 32 (item, language) pairs (zh 9, bn 11, sw 8, ja 1, ar 1, yo 1, es 1).
bn college_mathematics/27 is a translation error with date-damaged options too.
`analysis/common.load()` drops them and prints how many. Items are not removed from
`data/items.jsonl`; generation and scoring still run on them.

## Whole-file checks (why Christine's `check_alignment` can fail when ours passes)
Her check (`parametric_pilot/run_unlearning.py`) compares subject + gold letter row by row
over the whole MMMLU file and stops below 99%. Subject order is the same as cais/mmlu "all"
(alphabetical) in zh, yo and sw, so failures come from labels and one bad subject:
- **sw, 97.54%:** two subject labels are malformed, `college_mathematics_test.csv_sw-KE.csv`
  (100 rows) and `security_studies_test-sw-KE.csv` (245 rows). Gold letters: 0 mismatches.
  Fixed in our cleaner: regex `_test[.\-].*$` (`src/data.py`); `items.jsonl` unchanged.
- **yo, 99.27% (passes):** the same college_mathematics label (100 rows) and 2 gold
  mismatches (business_ethics, human_aging).
- **zh, 98.75%:** high_school_world_history is misaligned inside the subject: 176 of 237
  gold letters differ (about 75%, what random letters give), and the options belong to
  other questions. Not one of our 8 subjects.
- **Indonesian (ID-ID):** all 57 subjects pass, 100% of gold letters match. LaBSE not run.

## Caveats
- Only rows flagged by a check were read. A translation error with matching digits, no
  extra Latin words and a normal margin is invisible here.
- List B is a sample for es, zh, ja, ar, yo; unread flagged rows have an empty `verdict`.
- The hand calls are one reader's (Claude's, with Tom), mostly from the English side;
  No native speaker has checked them.
- Exclusions are per (item, language), so languages end up with slightly different item
  sets (751-760). Paired cross-language comparisons should use the items both languages keep.
