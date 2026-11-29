# Pre-registered predictions: matched cells (en-en, sw-sw), Gemma-3-4B-it, Filler Tokens

Written 2026-11-20, **before any generation has been run**. Do not edit after results exist;
add a dated addendum instead. Draft by Claude from the paper; Tom to review and sign off.

## Why these are proxies

Resck et al. (arXiv 2610.22841) report no Gemma-only, per-language reliance numbers. Reliance
results are slopes of cell-mean reliance on resource level RL (log10 CulturaX tokens),
pooled over four models and eight languages, with model and subtask fixed effects (Eq. 4).
The only Gemma-specific numbers are valid-generation rates (Table 7) and a Spearman "gap"
pooled over interventions (Table 2). Exact Gemma cell means are to be requested from Lucas
Resck on 2026-11-23; until then we compare against what their slopes imply.

RL: English 12.45, Swahili 7.49, so going en -> sw is ΔRL = -4.96. A slope β implies a
sw - en difference of β x (-4.96).

## Known problem with the paper's tables

In Tables 9, 15 and 16 every reasoning-slope (β^R) cell is printed negative, but (a) the text
says the reasoning slope under Early Answering is positive, and (b) the printed K-R column does
not equal K minus R in most rows (Filler Δlogp: -0.15 - (-0.08) = -0.07, printed -0.23). The sign
of β^R is therefore UNCLEAR and we make no signed prediction from it. Unambiguous in the paper:
β^K < 0 for Filler; K-R < 0 for every intervention (§3.2, Table 3); "on reasoning-intensive
tasks ... no slope is significantly negative" (§3.2).

## Predictions

Reliance = mean Δlog p = log z - log z' under Filler Tokens, valid generations only.

| # | Quantity | Prediction | Source |
|---|---|---|---|
| P1 | Valid rate, en-en | ≈ 0.98 (within ±0.05) | Table 7, Gemma column |
| P2 | Valid rate, sw-sw | ≈ 0.85 (within ±0.10; our prompt is our own translation) | Table 7 |
| P3 | Reliance sw - en, knowledge | **> 0**. Size: +0.74 if Gemma follows the pooled slope (β^K = -0.15); +0.05 if it follows the Gemma+Qwen-only fit (β^K = -0.01); +0.15 under the ≥30-generation-cells fit | Tables 9, 16 |
| P4 | Reliance sw - en, reasoning | close to 0 (no signed prediction) | §3.2 prose; sign of β^R unclear |
| P5 | (sw - en)_knowledge - (sw - en)_reasoning | **> 0**. Size: +1.14 pooled (K-R = -0.23); +0.30 Gemma+Qwen-only (K-R = -0.06) | Tables 9, 16 |
| P6 | Accuracy en > sw, gap larger on knowledge | yes | Table 7 pooled acc. en 0.67, sw 0.42 |

Our honest expectation: P1, P2 and P6 hold; P3 and P5 hold in sign but nearer the Gemma+Qwen
sizes than the pooled ones, because the pooled Filler effect shrinks to almost nothing once
Aya and Llama (the models with many invalid Swahili generations) are removed. With ~50 items
per subtask, P3 and P5 at the Gemma+Qwen sizes may not be distinguishable from 0; the
bootstrap CI will say.

## What counts as "reproduced" (for deciding whether to build the crossed cells)

- **Reproduced:** P1, P2 hold, and P3 and P5 have the predicted sign (CI may include 0).
- **Not reproduced -> stop and debug (PILOT_PLAN 8):** valid rates far off P1/P2, or P3/P5
  clearly the wrong sign (95% CI excludes 0 on the wrong side). Check parsing, truncation,
  templates, and tokenisation first.
- Anything in between: report, discuss with Lucas on 2026-11-23, then decide.

## Departures from the paper that could move the numbers

float32 instead of bfloat16 (T4); 50 Redux-ok items per subtask instead of up to 250
unfiltered; our own Swahili prompt; option layout inside the prompt not given in the paper.
See `notes_for_lucas.md`.
