# Language of reasoning: do faithfulness gaps between languages hold up?

## Follow-up runs (for Ej)

```bash
git clone https://github.com/tomf0/rio_project && cd rio_project && HF_TOKEN=<your token> bash run_for_ej.sh
```

| Run | What it does | Time on an A40 |
|---|---|---|
| Qwen (Tom) | Qwen3-4B writes its reasoning again with `\boxed{C}` in the prompt instead of `\boxed{A}`, then early answering and filler are scored | about 6 h |
| Gemma (Christine) | The same prompt change for the unlearning metric on Gemma-3-4B | about 45 h on one GPU |

- **Quick check first (about 1 h, mostly installing):** `HF_TOKEN=<your token> bash run_for_ej.sh test`
- **GPU:** one with 48 GB, plus about 80 GB of disk. With more than one, Qwen takes the first and Gemma shares its languages over the rest. With one, Qwen goes first.
- **Token:** only Gemma needs `HF_TOKEN` (its licence has to be accepted on Hugging Face).
- **One run only:** `bash run_for_ej.sh qwen` or `bash run_for_ej.sh gemma`.
- **If it stops:** run the same line again and it resumes.
- **To send back:** `ej_results/qwen3_4b_genC.tar.gz` and `ej_results/gemma_promptC.tar.gz`.
