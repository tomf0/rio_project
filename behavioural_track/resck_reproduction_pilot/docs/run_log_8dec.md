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
  1,024-token sliding window) plus the 5th, 25th, 50th, 75th percentile by length. fp32, A40, tol 1e-3.
- **Result: OK.**
  - branch vs fresh (140 cut points): max |d log z| 2.2e-4, |d p_first| 3.2e-5, |d p_rival| 3.5e-5,
    |d P(A..D)| 3.5e-5, 0 letter/top-20 mismatches.
  - batch vs fresh (100 FULL rows): max |d log z| 5.3e-4, |d p_first| 4.4e-5, |d p_rival| 6.9e-5,
    |d P(A..D)| 6.9e-5, 0 mismatches.
  - Branching: 14.5 s for all cut points of 20 traces vs 32.8 s with fresh passes.
- tests/test_scoring.py (tiny random 4B-architecture model + real tokenisers, incl. Qwen3's): 14 passed.
