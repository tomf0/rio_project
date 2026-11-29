# Running PILOT_PLAN_v2 on Kaggle: one session, all stages

Notebook: `kaggle/run_pilot_v2.ipynb`. Config: `config/kaggle_gemma3_4b_v2.yaml`.
(`run_matched.ipynb` is the v1 en/sw Filler notebook, kept for the record.)

Tested locally on an M1 with gemma-3-1b-it (hf backend, bf16, a few items) and with a tiny random
copy of the 4B architecture. vLLM and Gemma-3-4B in fp32 run only on Kaggle: the smoke run is
their first test. General Kaggle gotchas: `paper_replication/mgsm_paper/tom/kaggle/README.md`.

## One-time setup
1. Gemma licence accepted on huggingface.co for google/gemma-3-4b-it; a read token.
2. An Anthropic API key with a little credit (the smoke batch costs cents).
3. Kaggle notebook -> Add-ons -> Secrets: add `HF_TOKEN` and `ANTHROPIC_API_KEY`, tick both for the
   notebook. The notebook puts them in the environment only; nothing is written to disk.
4. The repo pushed to GitHub (the notebook clones it; pushing is how code reaches Kaggle).

## What one session does (cells 6-13)
| Cell | Stage | Runs on | Notes |
|---|---|---|---|
| 6 | S1 generate | vLLM, fp32, tensor parallel 2 | all prompts at once |
| 7 | equivalence check | HF, fp32 | smoke only; must print two `OK` lines |
| 8 | S2 submit | Anthropic Batches API | prints the estimate; refused above `PERTURB_MAX_USD` |
| 9 | S4 part 1 | HF, fp32, both GPUs | none, Early curve, early_sent, both fillers; overlaps the batch |
| 10 | S2 collect | API | waits for the batch (most finish within an hour) |
| 11 | S3 continue | vLLM | paraphrased 75% prefixes, greedy |
| 12 | S4 part 2 | HF | mistake, paraphrase |
| 13 | summary | CPU | timings, cell table, zip |

Each stage is a separate `python -m` process, so vLLM's GPU memory is released before the HF
scoring model loads (both are ~17 GB in fp32). Every stage appends its wall time and peak GPU
memory to `results/<run>/timings.jsonl`, which `analysis/budget.py` reads.

## Smoke run (`SMOKE = True`, 2 items per subtask x 4 languages = 64 generations)
1. kaggle.com -> Create -> New Notebook -> File -> Import Notebook -> `kaggle/run_pilot_v2.ipynb`.
2. Accelerator **GPU T4 x2**, Internet **On**, both secrets attached.
3. Run cells 1-13 one at a time. Read the output as you go:
   - cell 4: all tests pass (some skip);
   - cell 6: answers are boxed letters, zh/bn/sw traces are in the right language, few `length`;
   - cell 7: two `OK` lines;
   - cells 8/10: the estimate, then fidelity per language (one_edit, lang_ok, refused).
4. Paste the output of cells 3, 4, 6, 7, 8, 10, 11 and 13 back to Claude, and download
   `results_gemma3_4b_v2_smoke.zip` from the Output tab (unzip so that
   `results/gemma3_4b_v2_smoke/` lands in this folder). Then `python -m analysis.budget
   results/gemma3_4b_v2_smoke` projects the full run.

## Full run (`SMOKE = False`, the notebook's default)
1. Import the notebook (File -> Import Notebook -> `kaggle/run_pilot_v2.ipynb`), GPU T4 x2, Internet
   On, both secrets ticked.
2. Cell 1: `PERTURB_MAX_USD` (default $5; the estimate is printed in cell 8). `VLLM_ARGS = "auto"`:
   cell 3 patches vLLM (`src/patch_vllm_t4.py`: its Triton attention needs 80 KB of shared memory
   per block in fp32, a T4 has 64 KB; the patch halves the key tile for fp32 only) and cell 5 runs
   `src/vllm_probe.py`, which tries settings that leave room for the KV cache (fewer tokens per
   scheduler step: vLLM's warm-up holds fp32 logits over the 262k vocabulary for every token of a
   step) and uses the first that works; the notebook stops there if none does.
3. Save Version -> **Save & Run All (Commit)**: runs headless; you can close the browser.
4. Time limits: the session's clock starts in cell 1 (`SESSION_H = 11.5`). S4 part 1 stops 4 h
   before the end, collecting the batch waits at most until 2 h before, S3 starts only with 1.5 h
   left, S4 part 2 stops 15 min before. Scoring runs languages round-robin, so a run that stops
   early is balanced across languages. A failed stage does not stop the later ones; if the scoring
   check (cell 7) fails, scoring is skipped but generation and the API stages still run.
5. Next morning: open the version, read the log, download `results_gemma3_4b_v2.zip` (Output).
   If anything is unfinished: attach that version's output as a dataset to a new session, set
   `PREVIOUS_OUTPUT` to its `results/gemma3_4b_v2` folder and run again: every stage resumes from
   the rows already written, and a submitted but uncollected batch is collected (its id is in
   `perturb_batches.jsonl`).

## If something breaks
- **vLLM crashes warming up with "out of resource: shared memory":** a T4 limit in fp32; run
  `python -m src.vllm_probe {CONFIG} {ARGS}` in a cell and put the settings it prints in `VLLM_ARGS`.
- **vLLM refuses fp32 or crashes loading the model:** cell 3 sets `BACKEND = "hf"` when vLLM is
  not installed; if it is installed but crashes, set `BACKEND = "hf"` by hand and rerun from cell
  6. HF generation is fine for the smoke run but likely too slow for the full run: tell Claude.
- **vLLM out of memory:** add `max_model_len=4096` to `ARGS` (cell 3). S3 prompts that no longer fit
  then fail; the smoke run shows whether that happens.
- **Scoring out of memory:** the scorer halves its batch size itself; if a single long sequence
  does not fit, add `score_batch_tokens=4096` to `ARGS`.
- **`PyTorch and TorchAudio were compiled with different CUDA versions`:** rerun
  `!pip uninstall -y torchaudio`, then the failed cell.
- **Batch not submitted:** the estimate was above `PERTURB_MAX_USD`; raise it only after reading
  the estimate.
- **Batch still running when cell 10 starts:** cell 10 waits (prints every minute).
