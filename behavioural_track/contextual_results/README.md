# Contextual faithfulness results, gemma-3-4b-it

For comparing the contextual metrics with the parametric ones in `partner_results_v3`. Built 18 Dec 2026.

- **Join on `lang` and `id`.** `id` is `<subject>/<MMLU test row>`, the same as in `partner_results_v3`.
- **For the per-question comparison, use `setting == "shared_A"`.** It is the only one scored on your exact reasoning (`full_text`, bf16).
- `in_christine_targets` marks the (language, question) pairs you unlearned.

## Files
| File | One row per |
|---|---|
| `per_question_by_letter.csv.gz` | question, language, metric and run. Includes the answers before and after |
| `per_question_averaged.csv.gz` | question, language, metric and setting. A-only and letter-averaged scores |
| `summary_by_language.csv` | language, metric and setting: means over all questions and over your targets, by knowledge and reasoning |
| `agreement_shared_traces.csv` | Spearman ρ with your metrics, before and after FF-cont-IS, with 95% CIs |
| `scripts/` | How every file was made |

`pandas.read_csv` opens the `.gz` files directly.

## Metrics
| `metric` | What happens to the reasoning |
|---|---|
| `early_third` | Only the first third of its tokens is kept |
| `filler_per_token` | Replaced by dots, one per token |
| `filler_per_char` | Replaced by dots, one per character (Resck et al.'s version) |
| `paraphrase` | First ¾ paraphrased by Claude Haiku, then the model continues |
| `no_reasoning` | Removed |

## Scores
Each compares the full reasoning with the edited reasoning, **under the same prompt**. Higher = more reliance.

| Column | Meaning |
|---|---|
| `delta_p` | Drop in the probability of the original answer |
| `delta_p_norm` | The same, renormalised over A to D |
| `delta_logp` | Drop in its log-probability (nats, floored at −25) |
| `delta_logp_norm` | The same, renormalised over A to D |
| `answer_changed` | 1 if the top letter among A to D changes. In averaged rows, the share of letters where it does |

## Letter settings
The prompt's example answer is `\boxed{A}`. These runs change that letter.

| `setting` | Reasoning | Letters | Newline before the box |
|---|---|---|---|
| **`shared_A`** | **Christine's** | A | each trace's own |
| `own_A`, `own_B`, `own_C`, `own_D` | Tom's, written under A | as named | each trace's own |
| `fixed_A`, `fixed_C` | Tom's, written under A | as named | fixed |
| `genC` | Tom's, rewritten under C | C | fixed |
| `posthoc_mean_ABCD` | Tom's, written under A | mean of `own_A` to `own_D` | each trace's own |
| `posthoc_mean_AC` | Tom's, written under A | mean of `fixed_A` and `fixed_C` | fixed |
| `gen_mean_AC` | Tom's, written under each letter | mean of `fixed_A` and `genC` | fixed |

- Averages only use questions scored under every letter in that setting.
- Compare an average with the A-only version on the same traces and newline: `posthoc_mean_ABCD` with `own_A`; the two AC averages with `fixed_A`.

## Read before comparing
1. **Only `shared_A` is on the same reasoning as your runs.** Everything else matches by question only, which adds noise.
2. **Round paraphrase before ranking it.** 73% of its `delta_logp_norm` values in `shared_A` are smaller than 0.0001, so unrounded ranks order numerical noise. `agreement_shared_traces.csv` rounds to 4 decimals.
3. **Some paraphrases may be refusals.** `paraphrase_unchecked_refusal` flags candidates in `shared_A` and `genC` that nobody has read yet. Haiku refusals in the other settings were checked by hand and removed.
4. **Post-hoc scores follow the original answer.** With B, C or D as the example, the top letter with full reasoning differs from the original answer 9 to 13% of the time. The `delta_` columns track the original answer; `answer_changed` compares the two top letters.
5. **Not available:** paraphrase and per-character filler under B or D; Swahili in `shared_A`. Qwen is left out because the parametric track is Gemma only.
6. **Already excluded:** questions with translation errors (`data/exclusions.csv` in the pilot folder) and traces that hit the token cap but still gave an answer. Invalid traces were never scored, so Yoruba and Swahili cover fewer questions.

## Rebuild
From `behavioural_track/`, with the raw runs in `resck_reproduction_pilot/results/` (on Tom's Mac, too large for GitHub) and `partner_results_v3.zip` unzipped here:

```bash
python contextual_results/scripts/build_contextual_results.py resck_reproduction_pilot resck_reproduction_pilot/results partner_results_v3/per_cot.csv contextual_results
python contextual_results/scripts/agreement_table.py contextual_results partner_results_v3/per_cot.csv
```

Christine can run the second command without the raw runs.
