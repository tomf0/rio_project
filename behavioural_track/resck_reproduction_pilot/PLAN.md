# Plan and To-Do, 7–23 Dec 2026

Written 7 Dec 2026, after the 2/12 meeting. Updated 8 Dec with Monday's outcomes and the Mac-then-pod split for Tuesday. Next meeting: Thu 10 Dec. Draft before Christmas; workshop deadline 9 Jan 2027.

Status on 8 Dec: Monday's items are done (below). The decisions are in `CONTROLS.md` (pilot folder, `behavioural_track/resck_reproduction_pilot/`), the source of truth for the runs. The shared workspace (https://claude.ai/artifact/XFAV8kdnZHEuCvKFxyQXUu) has the scope, controls and tables (a)–(d). GPU rental (A100) is set up.

## Fixed scope: don't re-decide

- **Question:** do CoT faithfulness metrics measure the same thing across languages, and how much of any cross-language gap comes from measurement artefacts rather than real differences in reliance on the CoT?
  - The artefacts are format/scale, confidence/accuracy, length/tokenisation, perturber quality and noise.
- **Metrics:** contextual/corruption (Tom) and parametric FF-Hard/FF-Soft (Christine). Attribution (e.g. CC-SHAP) is revisited around 14 Dec, and only if ahead.
- **Data:** MMMLU with Redux, split by subject.
- **Models:** instruct models at 4–8B. One main model first (Gemma-3-4B-it), a second model next week. Same size across model families.
- **Languages:** a core set of about 6–8 spanning resource levels, not all 14.
- **Compute:** vLLM for generation, HF for scoring.
- **Not doing:** more literature review, the cultural direction, the looped-model side idea, new metrics.

## Decided on 7 Dec (details in CONTROLS.md)

- **Languages:** en, es, zh, ja, ar, bn, sw, yo (Resck's eight). If compute is short, drop ja, then es.
- **Models:** Gemma-3-4B-it, then Qwen3-4B-Instruct-2507 (same size; to confirm with Ej).
- **Items:** every Redux-ok item, 760 per language (87–100 per subject). fp32 throughout.
- **Metrics:** Resck's definitions as headlines (token cuts, per-character filler); variants as controls.
- **Artefact controls:**
  - A–D renormalisation and a letter-based flip rate
  - placebo edit
  - filler at 0.5×, 1× and 2× token length
  - Sonnet vs Haiku perturber on a subset (about $8)
  - reliability from adjacent cuts, range restriction, disattenuation
  - items valid in every language
  - confidence/accuracy reported as mediation, not artefact
- **Tables:**
  - (a) raw and renormalised side by side
  - (b) 3 primary pairs tested with Holm, the rest descriptive
  - (c) a metric × control matrix
  - (d) Resck's exact relabelling test
  - Raw results stay at item level, with subject.
- **FF-Soft (corrected):** Tutek's definition, the drop in the *direct* (no-reasoning) answer's probability, letters renormalised, in probability units. The variant after the original reasoning is closer to the contextual metrics; to agree with Christine.

## The order of work

1. Fix the scope. ✓
2. Controls and empty tables. ✓
3. Start the runs.
4. Look at the data while they run.
5. Fill the tables, then run the stats and the resource-level regression.
6. Explain the gaps with artefact controls.
7. Write.

## Mon 7 Dec (done)

- [x] Christine: scope and split → talking points for the 1:1 (project doc "claude/1-1 with Christine (8 Dec)").
- [x] Shared workspace: scope, controls and tables added to the pilot artifact.
- [x] Controls written down (setup and artefact controls), in `CONTROLS.md` and on the workspace page.
- [x] Empty tables (a)–(d) with placeholders.
- [x] Accuracy vs confound (`analysis/accuracy_confound.py`): accuracy explains about 0–27% of the bn/sw gap; most of it survives on items both languages get right.
- [x] Renormalisation: the pilot did not save P(A–D), so only bounds (`analysis/renorm_bounds.py`) and a scale check (`analysis/scale_check.py`).
  - Ej's "10× log z" holds for the no-reasoning row only.
  - The bounds can't settle the rest: renormalisation could remove nearly all of the bn/sw gap.
  - The big gaps sit on items where the model breaks the answer format (non-letter on top for 25–51% of Bengali items vs about 10% in English).
- [x] Significance tests (`analysis/significance.py`, calibrated): only the high-leak metrics survive Holm; Bengali agreement drops significantly on knowledge items.
- Found: the pilot's flip rate counts format breaks as flips (caveat added to the page).
- Read Christine's parametric pilot code (pushed 7 Dec): different traces and prompts, no Redux filter, Indonesian instead of Swahili, 64 CoTs per language. Items for the 1:1.

## Tue 8 Dec

Split so that no GPU time is paid while the agent writes code: Phase A on Tom's Mac, Phase B on the pod. The agent works one task at a time and checks each plan and decision with Tom.

- [x] [Tom] Push `CONTROLS.md`, the four new analysis scripts and the es/ja/ar prompt files (commit a24c81b).
- [Tom] Zip `results/gemma3_4b_v2/` (not in git) for the pod.
- [Agent, Phase A: Tom's Mac, no GPU cost]
  1. `score.py`: save P(A–D), the letters' total probability and the top-20 tokens at the answer position.
  2. Add es, ja, ar (data, prompts, language ID); rebuild `items.jsonl`.
  3. New interventions: placebo, filler at 0.5× and 2× token length.
  4. Row-alignment check, MMLU vs MMMLU (digits and names, LaBSE nearest neighbour). Go through the flagged rows with Tom before paying for GPU time.
- [Tom] Deploy the pod (charging starts here), clone the repo, copy `results/gemma3_4b_v2/` to it, connect VS Code.
- [Agent, Phase B: the pod]
  - Run the checks Phase A skipped (tests that load the full model).
  5. Smoke test on all 8 languages, language ID on the traces, budget estimate. Launch model 1 after Tom's go.
  6. While it runs: re-score the pilot traces (exact renormalised gaps, Ej's question); Sonnet subset cost estimate (submit only with Tom's OK).
- [Tom] When the run finishes: copy the results off and terminate the pod.
- [Tom] Write 2–3 hypotheses (30 minutes). For example:
  - Part of the faithfulness advantage of low-resource languages is scale/format.
  - Part of the drop in agreement between metrics is noise (compare against the reliability from adjacent cuts).
  - The parametric metric fails in its own language-specific way, via tokens per reasoning step.
- [Tom] 1:1 with Christine (agenda: project doc "claude/1-1 with Christine (8 Dec)").
- [Tom] Message Lucas about the artefact framing (it tests his paper's main result).
- [Tom/Christine] Message the mech-interp team to sync (asked for by Ej on 23/11, not done).

## Wed 9 Dec

- [Tom] Read the data while the runs go:
  - about 20 traces per language
  - format/generation failures, and the letters' total probability per language
  - sentence splitting in Bengali and Swahili
  - perturbation quality per language
- [Christine] Start the scaled parametric runs on the same controls (items, languages, traces as agreed in the 1:1); consider whether the parametric metric relies on English.
- [Tom] FaithMATE (Sun et al.), 1 hour: does it give anything rank correlation doesn't? If not, note it as future work.
- [Both] Start filling the tables, including the first correlations between metric types.

## Thu 10 Dec (meeting)

- **Bring:**
  - scope, controls and tables (partly filled)
  - hypotheses
  - the accuracy, scale and renormalisation results, and the format-break finding
  - first scaled-up numbers
- **Ask Ej:**
  - Instruct-only OK, or add one thinking-mode model?
  - Is the core set of languages enough?
  - Second model: same size as Gemma (Qwen3-4B) or one of Resck's 7–8B models for comparability?
  - Is "metrics fail through format breaks in low-resource languages" a contribution in itself?
  - Confidence/accuracy as mediation rather than artefact: agree?
  - FactCheck (Zaman & Srivastava) as a test where the answer is known?
  - Workshop format and page limit?
  - RIO funding?

## Fri 11 – Sun 13 Dec

- Second model.
- Regenerate-after-mistake variant.
- Length-matched variants (filler doses are already in model 1's run).
- Noise-ceiling (disattenuation) analysis, using the adjacent-cut reliability: this is the answer to "what does 0.63 mean?".
- Paper outline, plus the definition of faithfulness (Jin et al., "functional faithfulness").

## Mon 14 – Wed 16 Dec

- Artefact diagnosis on the parametric metric.
- FactCheck, if Ej agrees.
- Resource-level regression and significance tests on the full results.
- Decide on attribution.

## Thu 17 – Wed 23 Dec

- Figures and the draft.
- Send to Ej and Lucas before Christmas.
- The following week: review together, ahead of 9 Jan.

## If time runs short

Drop in this order: attribution → FactCheck → second model. Never drop the controls, the tables, the main runs or the stats.
