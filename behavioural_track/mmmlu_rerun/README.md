# Rerun: parametric unlearning on Resck et al.'s CoTs (what changed vs mmmlu_runpod/)

Goal of this run: extend Resck et al.'s methodology to parametric unlearning. The CoTs are made
with Resck et al.'s prompts (your partner's), the steps are unlearned with Tutek's NPO-KL on FF2,
and the parametric measures (FF-Hard, FF-Soft, specificity, capability) still use Tutek's direct
(Bowman) answer prompt. Search the code for "RERUN". The old folder is unchanged (it made the old results).

Same as before: google/gemma-3-4b-it, Resck et al.'s 8 subjects, lr 5e-6, SaT splitting, 5 epochs,
greedy decoding (as your partner). Languages this run: en es zh ja ar bn yo (7: Indonesian left out;
your partner uses Swahili, which SaT cannot split).

## Important notes for this run
- **`\boxed{X}` is left out of the unlearned CoT.** Following Resck et al., the CoT is the text
  before the LAST `\boxed{`; the box and the letter in it are not a step, so they are never
  unlearned. (The sentence that leads into the box, e.g. "so the answer is", stays as the last step.)
  So this run has no "with answer step" condition.
- **Validity (Resck et al.'s rule):** a CoT is valid only if the CoT before the box is non-empty and
  the box holds a single letter A-D. Invalid CoTs are not unlearned and are not used as retain samples.
  Validity per subject per language: `analysis/validity_by_subject_lang.csv`, and per run in `targets.json`.
- **10 planned CoTs per subject** (was 8), to make up for invalid ones. Invalid planned CoTs are dropped,
  not replaced (`--targets valid`); `--targets valid_topup` would replace them with the next valid CoT.
- **Answer with a CoT** (`cot_probs`, `orig_cot_answer_probs`, `new_cot_probs`) is read by teacher forcing:
  the A/B/C/D probabilities of the next token after the model's own text up to `\boxed{`. No extra
  "Given all of the above..." prompt any more. Check: the script prints how often the most likely
  letter there equals the boxed letter (should be ~100%; if not, see the tokenisation check in print_prompts.py).
- **New CoTs after unlearning**: only 1 question per subject per language (64), for qualitative reading.
  If it has no box, `new_cot_probs` is None.

## Prompt files (prompts/): the script stops if any is missing
| File | What | Status |
|---|---|---|
| `<lang>.yaml` | Resck et al.'s `cot_user` (with `{question}`) and `cot_assistant` (pre-filled trigger) | en es zh ja ar bn yo (from your partner) |
| `system.txt` | "You are a helpful assistant." (English); Gemma's template puts it at the top of the user turn, followed by a blank line | done |
| `question_format.txt` | `{question}` then `A. {A}` ... `D. {D}`, one per line (your partner's layout) | done |

## All changes
| What | Old run | Rerun |
|---|---|---|
| Questions | all MMLU rows | only MMLU-Redux 2.0 "ok" rows (`load_redux_ok`) |
| Capability set | 2 Qs from each of the other 49 subjects | minus high_school_world_history (96 Qs) |
| Alignment check | >= 99% of all rows + used rows | only the rows the split uses; any mismatch stops |
| CoT prompt | Tutek's "Human:/Assistant:" text | Resck et al.'s, in the chat template |
| Direct-answer prompt | Tutek's text | same words, in the chat template, model turn pre-filled with "The single, most likely answer is (" |
| CoT length | 300 tokens, cut at first blank line | 1024 tokens, stops at end-of-turn; no blank-line cut |
| CoT used | everything before the first blank line | everything before the last `\boxed{` |
| Answer with a CoT | extra answer prompt after the CoT | read at the `\boxed{` position |
| Unlearned CoTs | first 8 per subject | first 10 per subject, invalid ones dropped |
| Retain samples | any other CoT | valid CoTs only |
| New CoT after unlearning | every unlearned CoT | 1 per subject per language |
| Sanity checks | none | A+B+C+D mass on the capability set (`meta.json`); box letter vs most likely letter |

analyze.py: added FF_cont (Sun et al. 2026, arXiv 2605.24960, Eq. 7: per CoT, share of its unlearned steps whose unlearning flips the direct answer, at any epoch; FF_cont_final = last epoch only; then averaged over CoTs) and FF_soft_sum_final/mean/max (per CoT, FF-Soft summed over its steps, then averaged over CoTs); new-CoT flip rate over the new-CoT subset only; validity table added; `cut_at_blank_line` renamed `contains_blank_line`.

## Order on RunPod
1. Put all prompt files in `prompts/`.
2. `python print_prompts.py` : exact prompts in all 8 languages and the `\boxed{B}` tokenisation (tokenizer only).
3. `bash smoke_test.sh 2>&1 | tee /workspace/smoke_rerun.log` : CoTs only (en, ja, yo; 5 per subject). Read `cots.jsonl` and the validity table.
4. `STAGE=full bash smoke_test.sh ...` : seconds per step and steps per CoT, for the cost estimate.
5. Full run: `nohup bash run_all.sh > /workspace/run_all_rerun.log 2>&1 &` (results in /workspace/results_rerun).
