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
