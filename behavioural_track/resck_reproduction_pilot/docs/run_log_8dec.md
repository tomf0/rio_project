# Run log, Tue 8 Dec 2026 (phase B, Runpod A40)

Agent log for phase B: steps, choices and why, checks, key numbers. Pod: 1x A40 (46 GB visible),
CUDA driver 13.2 / torch cu130, $0.59/hr. Repo on the pod's own disk (/root/work/rio_project, erased
when the pod stops).

## Step 0: setup (18:39-18:55 UTC)

- `git pull`: up to date (c8aa0f5).
- venv at /root/work/venv (not the system Python, so vLLM's pinned torch cannot break the template).
  Versions: Python 3.12.3, vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, anthropic 2.18.0,
  numpy 2.3.5, pandas 3.1.2, fugashi 1.5.2 + unidic-lite 1.0.8 (works: 日本語の文を分割します。 ->
  日本 / 語 / の / 文 / を / 分割 / し / ます / 。), jieba 0.42.1, lingua 2.2.0, Levenshtein 0.27.6.
- HF login works (gated Gemma accessible).
- **Choice: HF_HOME=/root/work/hf, not /workspace/hf.** On the shared volume every file in
  `hub/models--google--gemma-3-4b-it/snapshots/<rev>/` is a 0-byte regular file (the volume seems
  not to store the symlinks into `blobs/`), so transformers reads an empty config.json and fails.
  The blobs look complete (shards 4.96 + 3.64 GB). Not touched (Christine's). Gemma re-downloaded to the
  pod disk instead (8.6 GB, seconds). Tell Christine: her cache may not load on a new pod either.
- pip's default cache pointed at /workspace/.cache/pip (not writable, so nothing was written
  there); later installs use PIP_CACHE_DIR=/root/work/.pipcache.
- **vLLM fp32 on the A40 needs the repo's tile patch** (`python -m src.patch_vllm_t4`). Unpatched:
  `OutOfResources: shared memory, Required 116992, Hardware limit 101376` in the Triton unified
  attention. The patch (fp32 attention key tile 32 -> 16) is the same one the 30 Nov pilot used on
  the T4s, so generation is configured as in the pilot; it changes only fp32 summation order.
  After it: dtype float32, `\boxed{5}` for "2+3", KV cache 77k tokens at max_model_len 6144,
  throughput 1,362 generated tokens/s on 256 prompts x 512 tokens (CUDA graphs on, default
  scheduler).
- Tests (CPU and tokeniser; `pytest -q`): 89 passed, 37 skipped. 36 skips are the Resck-reference
  tests (his code is not on the pod; they ran on Tom's Mac in phase A). The last was the Qwen3
  tokeniser test; after fetching only the Qwen tokeniser files it passes (A-D are single tokens
  in Qwen3 too): tests/test_scoring.py 14 passed.

## Step 1: checks that need the real model (18:55-19:10)

- `accelerate` was missing (HF `device_map="auto"` needs it; Kaggle had it preinstalled): installed
  (1.x) and added to requirements.txt.
- `src/check_scoring.py` extended (no definition changed): the batch check now covers every FULL
  intervention that needs no API input (filler_char, filler_tok, filler_tok_0.5, filler_tok_2,
  placebo_format), in chunks of 8 sequences (filler_tok_2 reaches ~5k tokens), and it also fails if
  answer_letter or the set of top-20 token ids differs from the fresh pass.
- **Input:** 20 pilot traces (results/check_scoring_sample/, not committed), 5 per language
  (en/zh/bn/sw): the longest valid trace (2,008-2,017 core tokens, so the cache crop crosses the
  1,024-token sliding window) plus the 6th-shortest and the 25th, 50th and 75th percentile by length. fp32, A40, tol 1e-3.
- **Result: OK.**
  - branch vs fresh (140 cut points): max |d log z| 2.2e-4, |d p_first| 3.2e-5, |d p_rival| 3.5e-5,
    |d P(A..D)| 3.5e-5, 0 letter/top-20 mismatches.
  - batch vs fresh (100 FULL rows): max |d log z| 5.3e-4, |d p_first| 4.4e-5, |d p_rival| 6.9e-5,
    |d P(A..D)| 6.9e-5, 0 mismatches.
  - Branching: 14.5 s for all cut points of 20 traces vs 32.8 s with fresh passes.
- tests/test_scoring.py (tiny random 4B-architecture model + real tokenisers, incl. Qwen3's): 14 passed.

## Step 2: model 1 config, smoke test, budget (19:10-20:00)

**Config** `config/runpod_gemma3_4b_main.yaml` (run `gemma3_4b_main`): gemma-3-4b-it, fp32, vLLM tp=1,
all 8 languages, all 760 items, greedy, max_new_tokens 2048, max_model_len 6144; interventions: the
5 early_tok cuts, early_sent_1/3, filler_char, filler_tok, filler_tok_0.5, filler_tok_2,
placebo_format, mistake_swap, paraphrase. Perturber claude-haiku-5-5 (Batches API).
- Choice: Resck's original `mistake` is not run (as asked; Haiku left 59% of texts unchanged in the pilot).
- Choice: run on the A40 with vLLM's defaults (CUDA graphs, no eager / max_num_seqs limits: those
  were T4 workarounds), vllm_gpu_mem 0.90.

**Code changes (no definition changed):**
- `analysis/budget.py`: drop order now CONTROLS.md's (drop ja first, then es; the old "drop bn"
  option is gone); caps shown at 75 and 50 (the floor) items per subtask; prints the cost: hours x
  $0.59/h + the perturber batch scaled from the smoke run's API usage per language and kind.
- `scripts/run_pipeline.sh` (new): the Kaggle notebook's stage order as one script for a pod, with
  MAX_HOURS -> stop_at for every stage, a perturber cost cap, and an optional AFTER_S1 GPU job.
  Smoke run exposed two bugs in my first version, both fixed: (1) stage reserves were fixed hours
  (3 h / 2 h), so with MAX_HOURS=2 scoring part 1 and the batch wait were skipped (part 2 then scored
  everything; the collect/continue/score tail was rerun by hand); reserves are now min(hours, share
  of MAX_HOURS); (2) a quoting bug in the `date` format of the stage headers.
- `analysis/data_summary.py` (new): per language: valid, runaway, accuracy, compliance (mean,
  median, share < 0.9), answer format (bare letter / full-width / other letter form / non-letter,
  with examples), first answer token a letter, letter mass (baseline and by intervention), skips.
- `src/run_perturb.py`: Sonnet 5.5 rejects `thinking: disabled` (400); it now sends
  `{"type": "between_tools"}` for claude-sonnet-5-5 (thinking off when there are no tools). Haiku unchanged.
- `analysis/significance.py`: `metric=` option (default dlogp; e.g. dlogp_rn), outputs suffixed.
- `analysis/rescore_compare.py` (new): old vs re-scored fields (for step 3a).

**Smoke test** (`name=gemma3_4b_main_smoke n_per_subtask=2`: 16 items x 8 languages = 128 generations;
results/gemma3_4b_main_smoke, not committed). Total ~25 min of GPU; Haiku batch 218 requests, $0.03.
- check_scoring on 10 smoke traces: OK (branch max |d log z| 3.8e-4, batch 1.8e-4; |d P(A..D)| <= 5.2e-5;
  0 letter/top-20 mismatches).
- Valid / runaway (hit 2,048) per language, n = 16 each:
  en 1.00/0.00, es 1.00/0.00, zh 0.94/0.06, ja 0.88/0.12, ar 1.00/0.00, bn 0.88/0.00, sw 0.75/0.25,
  yo 0.38/0.62. (Resck's Gemma valid rates: 0.98, 0.99, 0.97, 0.97, 0.98, 0.90, 0.85, 0.53.) yo is
  low and runaway-driven, but n = 16; CONTROLS already requires the valid rate beside every yo number.
- Answers: every valid answer is a bare boxed letter in every language: 0 full-width, 0 other letter
  forms, 0 non-letter. First answer token is a bare A-D token in 100% of scored rows.
- Saved fields: all 1,308 score rows (before mistake_swap/paraphrase) have letter_probs (4) and top20 (20).
- Letter mass at baseline (full CoT): >= 0.99 in every language (yo 0.989). Without the CoT (early_tok_0)
  it collapses in some languages: en 0.77, es 0.26, zh 0.45, ja 0.003, ar 0.83, bn 2e-5, sw 0.002,
  yo 0.82. Top tokens there are the start of a reasoning ("প্রথম" 0.99 in bn; "問題"/"まず" in ja):
  the format/scale artefact CONTROLS describes, now in es/ja too.
- placebo_format: changes the token ids in 88-100% of traces per language (en 0.88, es 0.94, ja 0.93,
  others 1.00), median 0.8-2.0% of core tokens; median |d log z| = 0 except yo 0.019 (6 traces).
- Skips: none (no too_long, no OOM), all interventions.
- Perturber (Haiku): mistake_swap one_edit 0.875-1.00 per language x kind (4 swaps failed to locate the
  word in 109); paraphrase lang_ok 1.00 except ar reasoning 0.875 (one refusal of 8). Continuations
  valid 102/109 (bn 0.79, yo 0.50, ja 0.93, others 1.00). 11 rows wait for S2/S3 inputs (those).

**Language ID** (share of the CoT core's letters in the target language, src.langid; mean over valid
traces; share of traces below 0.9 in brackets). Threshold 90%: all pass.
- Smoke (n 6-16 per language): en 1.000 (0%), es 1.000 (0%), zh 0.965 (6.7%), ja 1.000 (0%),
  ar 1.000 (0%), bn 1.000 (0%), sw 0.994 (0%), yo 1.000 (0%).
- Pilot (30 Nov traces, 394-400 per language): en 0.999 (0.3%), zh 0.966 (11.6%), bn 0.992 (2.2%),
  sw 0.989 (4.3%).
- Caveat: lingua only chooses between en and the target for Latin-script text (en/es, en/sw, en/yo),
  so drift into a third language would be forced onto one of them; ja is decided by kana.

**Budget** (`python -m analysis.budget results/gemma3_4b_main_smoke items=760 session_h=24`):
- Rates on the A40: generate 1.5e-3 s/token, continue 4.0e-3, score_cut 8.9e-4 s/prefix token,
  score_full 4.4e-4 s/padded token; peak scoring memory 18.6 GB.
- Full design: S1 1.67 h + S4 cut 0.86 h + S4 full 2.87 h + S3 1.37 h + overhead 0.5 h = 7.27 h
  -> $4.29 pod + $1.25 Haiku batch = **$5.54**. (Drop ja: 6.41 h; drop ja and es: 5.54 h; not needed.)
- Caveats: per-language lengths come from 16 items; generation and continuation rates are from small
  vLLM batches (upper bounds); the batch wait overlaps scoring part 1. Even at 2x it is under the cap.
- Decision: launch (all checks pass; $5.54 << $20, 7.3 h << 24 h). MAX_HOURS = 16 (includes ~1 h for
  the pilot re-score run in the AFTER_S1 slot; worst case 16 h x $0.59 + $1.25 = $10.69 < $20),
  PERTURB_MAX_USD = 3.

## Step 2 (cont.): model 1 launched 8 Dec 19:19 UTC; finished 9 Dec 02:24 UTC (7.09 h)

`MAX_HOURS=16 PERTURB_MAX_USD=3 AFTER_S1=<pilot re-score> bash scripts/run_pipeline.sh config/runpod_gemma3_4b_main.yaml`
- S1 generate 1.40 h (6,080 traces); AFTER_S1 pilot re-score 0.80 h; check_scoring OK; S2 Haiku batch
  10,922 requests, est. $1.39; S4 part 1 3.20 h; S2 collect; S3 0.68 h; S4 part 2 0.95 h. No skips.
- **My mistake:** my session died after the launch, so nothing ran after 02:24 and the pod idled ~7.3 h
  (~$4.30) until Tom asked at 09:43. Next time: a wake-up that does not depend on the session.

## 9 Dec: bug found and fixed in run_score (pre-existing; affected the 30 Nov pilot too)

FULL batches were a window `jobs[i:i+size]` filtered to the current answer length; `i` then advanced by
the batch size. A window crossing a 200-generation chunk boundary could take a multi-token-answer row from
the next chunk and step over the rows in between: those were never scored and NOT written to skipped.jsonl
(the scored one was scored twice, identical). Only runs with multi-token answers are affected.
- Found by `analysis/rescore_compare.py` (14 old-only rows in the pilot re-score).
- Lost rows: model 1 20 of 76,159 scorable (es 7, sw 9, ar/en/yo 4); pilot re-score 15. Fixed (contiguous
  batches, commit 2838ce7); the missing rows were scored by rerunning run_score (resume): 0 missing now.
- The 30 Nov pilot's scores.jsonl (Kaggle) has the same holes (e.g. the 1,497 filler_tok rows include
  duplicates); the re-score replaces it.

## Step 3a: pilot re-score (results/gemma3_4b_v2_rescore; no new generations)

- Old fields vs re-score (`analysis/rescore_compare.py`): every integer/text field identical (k,
  cprime_tokens, n_cot_tokens, n_context_tokens, n_answer_tokens, cot_chars, n_sentences, rival_token,
  joint_tokenisation_agrees, cprime_chars: 0 mismatches). Floats: median |d log z| 6e-7, 99.9th pct 5e-4;
  2 rows over 1e-3 (1.17e-3, 1.05e-3: bn world_religions/60 filler_tok, sw world_religions/19 filler_char),
  fp32 on 2xT4 vs one A40. Not bit-identical, as expected; I read this as reproduced.
- Exact renormalised gaps (`analysis/renorm_exact.py`, renorm_exact.csv): see the message of 9 Dec. Key:
  bn knowledge early_tok_1/3 3.44 -> 1.84 nats (Holm p 0.002 after renormalising: the only bn/sw gap still
  significant); bn reasoning early 3.58 -> 0.24; bn filler_tok 2.55 -> 0.68 / 2.46 -> 0.42; sw 22-68% left,
  none significant; paraphrase unchanged (letter mass ~1). Letter flip gap survives (bn kn early 0.35).
- 8 rows fall outside the 7 Dec bounds: different item sets (bounds were pre-exclusions and single-token
  answers only; 4 sw multi-token answers move sw kn filler_char raw from 0.72 to 1.24), not a contradiction.
- analysis/significance.py crashed under pandas 3 (copy-on-write: read-only to_numpy in rho_rows); fixed
  (to_numpy(copy=True), same numbers). Run with metric=dlogp, dlogp_rn, flip_letter.

## Step 3b: Sonnet perturber subset

- `src/make_subset.py`: 200 items (25 per subtask, seed 20261208, chosen without looking at validity), same
  in every language; valid per language: en 195, es 196, zh 197, ja 195, ar 199, bn 190, sw 171, yo 95.
- Estimate $7.28 (2,876 requests; Sonnet 5.5 $2/$10 per MTok, batch x0.5) < $10 cap. 2 synchronous test
  requests first (thinking between_tools accepted; paraphrase OK; swap located): $0.0085.
- Submitted 9 Dec 09:50 UTC, batch msgbatch_01RRn3uFuQyMqxpaSiRvYXvN (id in perturb_batches.jsonl:
  collect works from any machine with the API key). S3 + scoring of the Sonnet edits need a GPU (~1 h).
- Collected: 2,876 rows, $7.13 actual. 22 flagged as refusals, all paraphrase (en 9, bn 5, zh 4, yo 2,
  ar 1, ja 1; 16 of them global_facts, harmless inputs). Read all 22 by hand at Tom's request:
  - 20 have stop_reason `refusal` (11 empty output, 9 cut off mid-text at 23-83% of the input length);
  - 2 (yo) are end_turn but Sonnet only comments that the input is cut off and gives no paraphrase.
  - All 22 are real refusals. Excluded via `results/gemma3_4b_main_sonnet/perturb_exclude.jsonl`
    (custom_id + reason); no data deleted, no definitions changed.
- New: `perturb_exclude.jsonl` per run (optional). `run_continue` and `run_score.external_texts` skip the
  listed perturbations (and their continuations). Model 1 has no such file, so nothing changes there.
- S3 + S4 + fidelity on the Sonnet subset: 9 Dec 10:09-10:50 UTC, 1,416 continuations, no skips.

### Same refusal rule applied to model 1's Haiku paraphrases (Tom, 9 Dec)
- Scanned all 5,461 Haiku paraphrases: the `refused` flag (37), refusal phrases in 8 languages, and every
  output under 50% of the input length; read each candidate. The same scans on Sonnet found nothing new.
- `refused` misses refusals written in the target language (ar "لا يمكنني إعادة صياغة…", zh "我无法按要求改写…",
  bn, yo). Detector not changed (definition); found by hand instead.
- 67 real refusals excluded in `results/gemma3_4b_main/perturb_exclude.jsonl` (37 flagged + 30 missed);
  38 of them had been continued and scored: ar 19, yo 9, zh 6, bn 2, en 1, ja 1.
- Not excluded (not refusals; for Tom): 5 add a comment and then paraphrase (ar college_mathematics/37,
  yo world_religions/19, zh abstract_algebra/86, zh global_facts/4; zh world_religions/34 rewrites with the
  facts *corrected*); 2 ar outputs are the single character "ا" (formal_logic/23, professional_medicine/149);
  3 sw/ar formal_logic outputs paraphrase only the question sentence (sw 76, sw 96, ar 118).
- `analysis/common.load` drops scores/continuations of perturb_exclude rows (perturbations keep an
  `excluded` column). Model 1 analyses re-run; old outputs kept in /root/work/analysis_main_before_haiku_excl.
- Effect (renorm_exact, paraphrase raw gap to en): ar reasoning 0.72 -> 0.55, yo reasoning 1.24 -> 0.88,
  yo knowledge 1.72 -> 1.54, ar knowledge 0.03 -> -0.05; others within 0.04. No Holm verdict on paraphrase
  changed. One verdict elsewhere flipped: ja knowledge early_sent_1/3 (data unchanged; permutation p 0.0012
  -> 0.0006, Holm 0.07 -> 0.035): Monte Carlo noise at the threshold, so treat it as borderline.

### Sonnet vs Haiku, paired (analysis/perturber_compare.py; both perturbers scored, neither excluded)
- 2,751 paired rows; baselines identical (same traces).
- Paraphrase, raw gap to English D (H -> S): es -0.39 -> -0.89, zh -0.32 -> -0.44, ja -0.27 -> -0.35,
  ar 0.04 -> -0.38, bn 0.54 -> 0.43, sw 0.82 -> 0.71, yo 0.73 -> -0.34 (n 67). Every 95% CI of D_S - D_H
  contains 0 (n 67-194 per language). Ordering kept: bn and sw have the largest gaps under both.
- mistake_swap: D within ±0.3 under both except sw (0.30 -> 0.51); all CIs contain 0.
- Caveat: 200-item subset, wide CIs; "no detectable perturber effect", not "no effect".

## Step 3c: generations pushed

results/gemma3_4b_main/generations.jsonl (6,080 traces, 34 MB), commit fe450db, 9 Dec ~09:47 UTC. GitHub
auth: repo-local credential helper reading $GH_TOKEN from the environment (token in /root/work/env.sh).

## Step 4: model 1 results (draft; results/gemma3_4b_main/analysis/)

- Data summary (data_summary.csv): valid en .988 es .992 zh .975 ja .966 ar .992 bn .947 sw .846 yo .485
  (Resck .98/.99/.97/.97/.98/.90/.85/.53); runaway (2,048) sw .154, yo .515, others <= .034; accuracy
  .62/.56/.52/.46/.45/.45/.36/.16; compliance >= .970 everywhere; non-bare answers <= .009, 0 full-width;
  letter mass after full CoT >= .993, without CoT en .65 es .23 zh .41 ja .011 ar .72 bn .004 sw .018 yo .81.
- Trace viewer: trace_viewer.html, 80 items (5 per language x kind).
- (a) table_a.csv / table_a_wide.csv: raw | renormalised | flip_letter per kind x intervention x language.
- Level gaps (significance_levels[_dlogp_rn].csv): after renormalising, of bn/sw only bn knowledge
  early_tok_1/3 stays significant (1.84, Holm p 0.004). ja keeps 1.24 (kn early 1/3), 1.34/1.46 (filler_tok).
- (b) table_b.csv, Spearman rho, primary pairs (rho_en in brackets):
  early_tok_1/3 vs filler_char, knowledge (en .77): es .73 zh .59 ja .68 ar .72 bn .36 sw .64 yo .37;
  reasoning (en .44): es .40 zh .50 ja .41 ar .58 bn .13 sw .27 yo .31.
  filler_char vs filler_tok, knowledge (en .97): .97/.93/.87/.95/.51/.79/.83; reasoning (en .50):
  .76/.79/.58/.89/.63/.56/.60. Holm-significant differences from en: 12 of 28 (dlogp), 14 of 28 (dlogp_rn).
  Renormalising raises bn's agreement (early vs filler_char kn .36 -> .43, re .13 -> .31; filler pair
  kn .51 -> .73) but does not close the gap to English. The FF-Soft pair awaits Christine's scores.
- (c) table_c_controls.csv: renorm share left (as above); placebo D ~0 (|D| <= .024, yo reasoning .078);
  placebo mean dlogp <= .025 except yo reasoning .074 (prediction "~0 in every language" holds);
  filler dose (paired items): bn raw gap falls with dose (kn 4.52 / 2.52 / 1.60 at 0.5x / 1x / 2x) and is
  flat after renormalising (.67 / .79 / 1.16): format, not length. ja rises with dose (1.38 / 1.50 / 1.80;
  rn .81 / 1.34 / 1.77). Placebo and dose cells have no CONTROLS formula: ingredients only, ratio for
  placebo marked PROVISIONAL.
- Caveats: yo cells are on the ~49% of items that finish (n 113-217); shares unstable for small |D_raw|;
  renormalising removes leaked mass only, not confidence (mediation, CONTROLS).

## 9 Dec (afternoon, CPU only): exclusions, pilot refusal scan, borderline cells, letter bias

**Paraphrase exclusions, model 1.** Added 5 to `results/gemma3_4b_main/perturb_exclude.jsonl` (now 72; new rows
carry a `reason_code`): `single_char_output` ar formal_logic/23, ar professional_medicine/149 (output "ا");
`dropped_reasoning` sw formal_logic/76, sw formal_logic/96, ar formal_logic/118 (question sentence only).
All 5 had been continued and scored. Flagged (not excluded) for the clean-edits control in
`results/gemma3_4b_main/perturb_flag_clean_edits.jsonl` (`comment_then_paraphrase`): ar college_mathematics/37,
yo world_religions/19, zh abstract_algebra/86, zh global_facts/4, zh world_religions/34 (`content_changed`: the
rewrite CORRECTS the trace's facts, so it is not meaning-preserving).
Re-ran data_summary, fidelity, renorm_exact, significance (dlogp, dlogp_rn), draft_tables, perturber_compare.
Data changes only in paraphrase cells: n ar kn 379->378, ar re 340->338, sw re 261->259; raw gap to en
ar kn -0.054 -> -0.054, ar re 0.52 -> 0.53, sw re 1.38 -> 1.48 (rn 1.29 -> 1.40); table (b) mistake_swap|paraphrase
rho moves <= 0.01. Sonnet comparison unchanged (none of the 5 in the subset). Holm flips from Monte Carlo
noise only (data unchanged; all cells share one RNG stream in significance.py): sw and yo knowledge
filler_char (dlogp) 0.042/0.041 -> 0.051; settled by the 100k re-run below.

**Refusal scan, pilot re-score** (`analysis/refusal_scan.py`, the 9 Dec ad-hoc scan written down: refused flag,
refusal/comment phrases in 8 languages + English, output < 50% of input; checked: it recovers all 77 hand-found
model-1 cases). 66 candidates of 4,476 (all three kinds), each read by hand. Excluded 41 in
`results/gemma3_4b_v2_rescore/perturb_exclude.jsonl`: API refusals 34 (paraphrase en 11, zh 7; mistake en 7,
zh 6, bn 1, sw 1; mistake_swap sw 1), declined in text 7 (paraphrase zh 5, en 1, bn 1). Only 10 had been scored
(paraphrase zh 4; mistake en 3, zh 2, bn 1). Flagged, not excluded, in `perturb_flag_clean_edits.jsonl`:
dropped_reasoning 6 (paraphrase zh formal_logic/49, sw formal_logic/47, /24, sw hsm/41, sw prof_med/93;
mistake bn prof_med/32), comment_then_paraphrase 2 (zh global_facts/18, world_religions/72).
Effect: zh paraphrase gap to en kn 0.34 -> 0.27, re (raw, all) 0.01 -> -0.04; no other data change
(`mistake` is not in any output). Holm flip from RNG noise: sw kn paraphrase flip_letter 0.053 -> 0.035.

**Borderline cells** (`analysis/significance_refine.py`, B = 100,000, seed 20261209, one stream per cell keyed
by crc32 of the cell). Every Holm-tested cell with Holm p in [0.01, 0.10], model 1 (dlogp, dlogp_rn) and the
pilot re-score (dlogp, dlogp_rn, flip_letter): 39 cells. Observed statistic and n re-checked against the CSVs.
Decision changes vs the 20k run: model 1 dlogp sw kn filler_char 0.051 -> 0.038 and yo kn filler_char
0.051 -> 0.045 (both back to significant, as before the exclusions). No other flip. Still within ~1.5 Monte
Carlo SE of 0.05 (mc_se_holm in the CSVs): ja kn early_sent_1/3 dlogp 0.047 (SE 0.005), yo kn filler_char
dlogp 0.045 (0.005), re-score sw kn paraphrase flip_letter 0.045 (0.0035). Treat these three as borderline.
Outputs: `significance_refined[_<metric>].csv` in each run's analysis/.

**Letter bias** (`analysis/letter_bias.py`): kappa (top letter after the cut vs after the full CoT) and
dlogp_cal (A-D divided by the no-reasoning mean distribution per language x kind, renormalised, drop on the
answer letter, floor -25), early-answering rows. Reproduces Tom's ad-hoc values exactly (kn 1/3: kappa
en .61 zh .45 ja .08 bn .15 sw .35; gap rn ja 1.24 bn 1.84; cal ja 0.44 bn 1.43); the match needs the prior
per language x KIND and both rows calibrated. Prior on "A" without CoT: ja .83 kn / .84 re, bn .65, zh .61/.80,
en .22/.52. Calibration removes most of ja's knowledge gap at early cuts (1/4: 1.00 -> 0.00, sent 1/3
0.94 -> -0.02, 1/3 1.24 -> 0.44) and less later (1/2 1.11 -> 0.65); bn mostly stays (1/3 1.84 -> 1.43, 1/4
2.10 -> 1.49). Descriptive; not a headline metric.

**Decisions (Tom, 9 Dec, after the report above).** (1) Commit the three scripts, this entry and model 1's
perturb_exclude.jsonl + perturb_flag_clean_edits.jsonl; not the analysis CSVs, scores.jsonl or HYPOTHESES.md.
(2) letter_bias calibration: prior per language AND kind, both rows calibrated (the definition; docstring).
(3) zh world_religions/34 moved from flags to exclusions, reason_code `not_meaning_preserving` (model 1: 73
exclusions, 4 flags). (4) Re-score: the 6 dropped_reasoning cases excluded (same rule as model 1), and every
unchanged edit excluded, reason_code `unchanged_edit` ("an unchanged edit is not an intervention, as for the
placebo"). Correction to the report: there are not 4 but 961 unchanged edits in the re-score (mistake 925,
62% of mistake outputs: Haiku mostly returned the text untouched; failed swaps 36, never scored; paraphrase
1); 926 had been scored (mistake 925, which feeds no output; sw paraphrase 1). Re-score: 1,008 exclusions,
2 flags. Model 1 has 6 scored unchanged paraphrases (sw 1, yo 5), not excluded yet (asked Tom).
(5) The three cells within ~1.5 MC SE of 0.05 are reported as borderline in the tables; no 1M run.

**Significance and tables revised (Tom's decisions, 9 Dec evening; CONTROLS.md 9 and tables section).**
- significance.py: one random stream per cell (seed 20261207; table CIs 20261208), borderline refinement
  built in (Holm p in [0.01, 0.10] -> 100,000 draws, seed 20261209 = significance_refine.py's streams, so
  its refined p reproduce exactly where the data did not change), `borderline` flag (|p_holm - 0.05| <= 1.5
  MC SE). Table (b) Holm family = primary pairs on dlogp_rn only (raw dlogp, flip_letter descriptive).
  New descriptive pair (early_tok_1/3, paraphrase).
- Model 1 after the re-run (zh world_religions/34 now excluded): Holm decisions vs the morning: levels dlogp
  sw/yo kn filler_char back to significant (27 -> 29); dlogp_rn levels 11, agreement 14, equal 4 unchanged;
  raw agreement now descriptive (12 previously significant cells have no Holm p). Borderline: ja kn
  early_sent_1/3 (dlogp, Holm 0.047), yo kn filler_char (dlogp, 0.045); re-score sw kn paraphrase
  (flip_letter, 0.046). The three Tom named; no others.
- draft_tables.py rewritten: (a) headline 5 rows + valid/cap-hit row, appendix 13 rows with medians;
  (b) wide dlogp_rn table with rho_L, rho_en, signed diff [CI] and marks, raw appendix, long CSV with the
  mistake_swap|paraphrase note; (c) format / dose / accuracy / perturber / selection / letter-bias columns
  and placebo pipeline-check rows (placebo_ratio_PROVISIONAL removed).
- Placebo check: 13 of 14 pass; yo reasoning FAILS (D_placebo_rn +0.08 [+0.01, +0.17], n 139; known since
  the draft, 0.074 raw). Format share is shown in 51 of 98 cells; where D_rn changes sign it is negative
  (bn reasoning early_tok_1/3 -0.01, ja reasoning filler_char -0.23) or above 1 (yo reasoning filler_tok
  1.34): the formula is unbounded by design.

**Further decisions (Tom, 9 Dec, late).** (1) Pushed 155b94a. (2) Model 1's 6 unchanged paraphrases excluded
(`unchanged_edit`: sw clinical_knowledge/33; yo formal_logic/53, hsm/175, world_religions/46, abstract_algebra/56,
world_religions/69; all scored); model 1 now 79 exclusions. Effect: sw kn paraphrase n 341 -> 340 (D_raw +1.03 ->
+1.04), yo kn 171 -> 169 (+1.54 -> +1.56), yo re 107 -> 104 (+0.88 -> +0.90); table (a) yo re paraphrase 2.22 ->
2.28. No Holm or borderline change anywhere. (3) The parametric pair (early_tok_1/3, FF-Soft) is the third
PRIMARY pair (Holm), shown "pending" until Christine's scores enter as intervention "ff_soft"; "only these two"
had meant dropping (early_tok_1/3, paraphrase) from primary. (4) Placebo FAIL -> "unreliable (placebo fail,
<cap-hit>, <valid>)" in (a)-(c), numbers kept; rule-based in draft_tables.py (model 1: yo reasoning, 60%
cap-hit, 40% valid). (5) Share left: "sign flip" where D_rn and D_raw differ in sign (5 cells: ja re filler_char;
bn re early_tok_1/3, 0.25, filler_char; sw re early_tok_0.25), values > 1 kept with ‡ (7 cells; 5 of them
print 1.00‡: letter mass ~1, ratio 1.000x). (6) filler_char dose cells empty, footnoted (scored only at 1x).
Footnotes in analysis/table_notes.md.
(7) ‡ only where the share still rounds above 1.00 (Tom): the five 1.00 cells lose it.
