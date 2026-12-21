# Parametric run with `\boxed{C}` as the prompt's example letter

Christine's FF-cont unlearning run on gemma-3-4b-it, repeated with the CoT prompt's format example changed from
`\boxed{A}` to `\boxed{C}`. Nothing else changes. It is the shared robustness check with Tom's contextual `genC`
setting: in the main run, flips after unlearning drift towards A (the example letter), which inflates CoT FF-cont-IS
by about 1.9 points (project analysis `example_letter_bias/`).

## Run it

The commands are in the repository's top-level `README.md` ("Follow-up runs"):

- **Option 1:** three A40 pods on **one shared network volume**, one line each (`LANGS="en es"` / `"zh ja yo"` /
  `"ar bn"`, `ALL_LANGS` = all seven, `OUT` on the volume, `VENV` on each pod's own disk). About a day.
  The volume is required: phase 2 waits for every MATCH_LANGS language's base CoTs to pick the matched questions.
  The pods unpack the kit once (a lock), each runs its own identity check, and the pod that finishes last runs the
  analysis over all languages and writes the tarball.
- **Option 2:** one A40 pod, one line: `HF_TOKEN=<your token> nohup bash run_for_ej_christine.sh gemma > gemma.log 2>&1 &`
  (~51 GPU-h; with several GPUs on the pod the languages are shared out over them).

Each line installs everything, checks the environment and reproducibility (below), and stops with a message in its
log if either fails, before any long work. Re-running the same line resumes. Send back
`ej_results/gemma_promptC.tar.gz`. `HF_TOKEN` must belong to an account that accepted the Gemma licence.

## Environment (must match the main run)

The CoTs are greedy bf16 text. They are identical to what Christine's pipeline writes only if the arithmetic is the
same, so `run.sh` checks all of this and **stops** if anything differs:

| What | Required | How |
|---|---|---|
| GPU | **NVIDIA A40** (48 GB) | Pick A40 when creating the pod. Other GPU types pick other kernels and change the text. |
| NVIDIA driver | supports CUDA 12.9 (575 or newer; the main run had 595.112.07) | RunPod A40 hosts do |
| torch | **2.8.0+cu129** | installed by `run.sh` from `download.pytorch.org/whl/cu129` into a fresh venv (not PyPI's default cu128 build) |
| transformers etc. | **transformers 4.57.6**, tokenizers 0.22.2, wtpsplit 2.2.3, datasets 5.0.1, ... | the kit's `env/requirements_pinned.txt`, installed by `run.sh` |
| Python | 3.12 (Ubuntu 24.04, as the main run's pod) | RunPod PyTorch image, Ubuntu 24.04; needs `python3-venv` |
| Model | `google/gemma-3-4b-it` at commit `093f9f38…` | checked against the Hub; unchanged since March 2025 |
| Disk | ~80 GB | |

Then **stage 1, the identity check** (~10 min per language), regenerates 2 of Christine's original A-prompt CoTs per
subject per language with the unchanged kit and requires byte-identical text (`compare_cots.py`). If it fails, stop
and send `ej_results/gemma_promptC/identity_check*.log` to Christine. Passing it means this machine writes exactly
the CoTs her pipeline would write, so the C CoTs should also match Tom's bf16 C traces made with the same kit.
`ALLOW_ENV_DIFF=1` continues past a version mismatch (the identity check still decides); `CHECK_K=0` skips the check
(not advised).

## What it runs

| Stage | What | Code | Time (one A40) |
|---|---|---|---|
| 0 | environment and model-revision check | `run.sh` | minutes |
| 1 | identity check under the A prompt | `partner_kit_v3.zip`, unchanged | ~1 h |
| 2 | base CoTs under C (400 per language), then unlearning: 19 matched questions per subject, 3 steps per CoT, lr 5e-6, NPO beta 0.1, mean NLL, 3 regenerated controls per step | `partner_kit_v3.zip` (the main run's code, packed during the main run on 14 Dec), only the example letter changed | ~45 h |
| 3 | direct-answer controls: re-unlearns exactly the recorded steps and reads the direct answer of the target and 3 controls per step, arms A Cp Bp Bt (en: A Cp), as the main run's second pass | `direct_pass/` = the current kit (project files `pilot_lr_beta_v2/`), letter changed. Same `--direct_only --steps_from_results` path as the main run's `results_directctl.jsonl`; `analysis/direct_controls/reproduction.csv` checks that it reproduces the stage-2 target flips | ~5.5 h |
| | `analyze.py`, `analyze_direct_controls.py`, tarball | | minutes |

Options: `LANGS="en zh ar"` alone (one pod) needs `MATCH_LANGS` set to a subset of it (otherwise the run refuses
to start: it would wait 24 h for languages nobody makes); several pods set `ALL_LANGS` instead; `DIRECT=0` skips
stage 3; `MAX_HOURS` per stage (default 96).

The matched questions are picked again from the new CoTs, so a few differ from the A run; the comparison pairs the
runs on the questions they share.

## Outputs (`gemma_promptC.tar.gz` → `results/`)

- `gemma-3-4b-it/<lang>/cots.jsonl`: the C base CoTs (for Tom's contextual scoring, the "shared_C" setting)
- `gemma-3-4b-it/<lang>/results.jsonl`, `results_directctl.jsonl`: unlearning results
- `analysis/per_cot.csv`, `analysis/direct_controls/per_cot_direct.csv` and the usual tables
- `identity_check*.log`

To check the C CoTs against Tom's bf16 C traces (laid out as `<dir>/gemma-3-4b-it/<lang>/cots.jsonl`):
`python compare_cots.py results --ref <dir>` from the kit's `code/` folder. Identical means his existing scores
are already on the same CoTs; otherwise he scores these.

## Comparison rule (fixed 2026-12-21, before any C result)

CPU only, a few seconds. `compare_promptC.py` is kept with Christine's analysis files, not in this repository:

```bash
python -I compare_promptC.py --a_root <main run results_v3_fixed> --c_root <untarred results> --out <dir>
```

The A root is the main run with its direct pass (project files `main_results.zip` + `gemma_v3_results.zip`). The runs
have different CoTs, so they are paired by question; CIs are bootstraps over questions.

- **R1, headline (CoT FF-cont-IS, `FF_cont_corrected`)**: "different" if the pooled C − A shift has a CI excluding 0
  and is at least 4 points, or the language × prompt interaction has p < 0.05; otherwise "robust". The C-run effect
  must also stay above 0. Single-language shifts under 8 points count as unresolved. These are the thresholds of the
  sensitivity check (kit CHANGES row 101).
- **R2, direct answer (Cp, `FF_cont_direct_corrected_Cp_run9`)**: "different" if the language-order Spearman is below
  0.5 or the interaction has p < 0.05 (row 101's direct rule).
- **R3, cause of the drift**: bias_X = FF-cont-IS minus its X-neutral version (flips to X removed, the rest × 3/2).
  "Example letter" if the drift to C appears and the drift to A goes away, with no drift to A left; "position of
  option A" if the drift to A stays and nothing moves; "both" or "unresolved" otherwise. With new CoTs the noise is
  larger than in the A run's +1.9 [0.4, 3.4], so "unresolved" is a likely outcome.
- **R4, check of the CPU correction** (read only if R3 says "example letter"): the C run's C-neutral FF-cont-IS should
  equal the A run's A-neutral 4.9 points (CI of the difference includes 0).

Tested on the A results: an A-vs-A comparison gives zero shifts and reproduces 6.8 → 4.9 and the +1.9 bias; an A run
with A and C swapped in every regenerated letter gives "example letter" and "consistent".
