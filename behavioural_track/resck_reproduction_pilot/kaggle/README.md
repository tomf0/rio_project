# Running the matched-cell reproduction on Kaggle

Tested locally on an M1 with gemma-3-1b-it (bf16, hf backend, 4 items). The vLLM path and
Gemma-3-4B in fp32 have NOT been run yet: the quick-check cell (3) is the first test of both.
General Kaggle gotchas are in `paper_replication/mgsm_paper/tom/kaggle/README.md`.

## One-time setup
1. Gemma licence accepted on huggingface.co for google/gemma-3-4b-it; a read token.
2. In the Kaggle notebook: Add-ons -> Secrets -> add `HF_TOKEN`, and tick it for this notebook.
3. This folder pushed to GitHub (the notebook clones the repo).

## Each run
1. kaggle.com -> Create -> New Notebook -> File -> Import Notebook -> `kaggle/run_matched.ipynb`.
2. Accelerator **GPU T4 x2**, Internet **On**.
3. Run cells 1-3. Read the check output. Stop if sw traces are not Swahili, answers are not
   boxed letters, or many rows are `length`.
4. Save Version -> Save & Run All (Commit). Download the zip from Output, unzip so that
   `results/gemma3_4b_matched/` lands in this folder, then
   `python -m analysis.table results/gemma3_4b_matched` locally.

## Risks specific to this run (first time through)
- **vLLM in float32 on a T4.** vLLM's attention backends are tuned for fp16/bf16; fp32 on
  Turing may be refused or slow. If cell 3 fails in vLLM, rerun cell 3 onwards with
  `BACKEND = "hf"` (HF generation spreads the model over both GPUs, slower but known to work).
- **Memory.** fp32 weights are ~17 GB (incl. the unused vision tower), ~8.6 GB per T4 with
  tensor parallel 2. If vLLM runs out of memory, add `max_model_len=3072` to the commands.
- **Time.** Not measured yet. Scoring is 2 forward passes of up to ~2.7k tokens per valid
  generation (~1,600 passes). Cell 3 prints timings: extrapolate before committing.
