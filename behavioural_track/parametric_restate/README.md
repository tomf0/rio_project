# Two robustness checks on the A800 prompt A run

1. **Restatement test** (`run_restate.sh`)
2. **Continue-from-step check** (`run_continue.sh`)

They are independent. Neither has been run on a GPU yet, so start with the tests.

## Run both on RunPod

Use **A100 SXM 80GB** pods. The A800 is an A100 with a slower link between GPUs, and this program uses one GPU at a
time. The first thing each run does is regenerate 4 CoTs per language and compare them with the A800 run word for word.
It stops if they differ. A100 PCIe, H100 or A40 pods are not equivalent, and the scripts refuse them.

```bash
cd /workspace && git clone https://github.com/tomf0/rio_project && cd rio_project/behavioural_track/parametric_restate
export HF_TOKEN=...  VENV=/root/venv  LANGS="ar es bn en zh ja"
bash run_restate.sh test && bash run_continue.sh test      # up to about 30 min each
export JOBS_PER_GPU=2
nohup bash -c 'bash run_restate.sh; AUTO_STOP=1 bash run_continue.sh' > /workspace/checks.log 2>&1 &
```

Several pods need no shared disk: give each its own `LANGS`, copy their `ej_results/gemma_restate_A_*.tar.gz` and
`gemma_cont_A_*.tar.gz` files to one place, and run `bash run_restate.sh merge FILES` and `bash run_continue.sh merge FILES`.

## Time and cost

| GPU-hours, without Yoruba | At the A40 run's speed (one job per GPU) | At the speed logged on the A800s |
|---|---|---|
| Restatement test, up to 3 steps per CoT | 12 | 20 |
| Restatement test, `STEPS=1` | 4.5 | 8 |
| Continue-from-step check | 12 | 21 |

The A800 logs are slower than the A40 logs in every language (Arabic: 133 against 51 seconds per step). An A100 should
not be slower than an A40, so the first column is the better guess for a pod of your own. Not measured yet: the tests
print the seconds per step.

- `JOBS_PER_GPU=2` (3 may also fit in 80 GB) runs languages side by side. Generation takes most of the time and uses
  little of the GPU, so this should shorten the run. The gain has not been measured.
- `STEPS=1` widens the restatement test's interval from about +/-3.8 to +/-5.1 points (CoT answer).
- Leaving out Yoruba (`LANGS` above) does not change the pooled results.

# 1. Restatement test

**Question.** When a reasoning step is unlearned and the answer flips, is that because of what the step says, or would
unlearning any text from the same CoT do it? Some steps only repeat an answer option or part of the question. They hold
no reasoning, and the main run left them out. This test unlearns those steps instead.

**Why again.** The first restatement test used the A40 CoTs. The A800 runs wrote new CoTs, so their steps differ.

## Options

- It uses every visible GPU (`CUDA_VISIBLE_DEVICES`), one language per GPU at a time. Running the same line resumes.
- `VENV=<path of the main run's venv>` skips the installation.
- `RUN=C` does the same for the prompt C run (1,006 steps, optional).
- `STEPS=1` unlearns one step per CoT, as the A40 test did (367 steps).
- It stops if the GPU or the package versions differ from the main run, or if the model no longer reproduces the main
  run's CoTs word for word. Another GPU type would mix hardware noise into the flips.
  The A100 SXM 80GB is let through to the CoT check.
- It reads `ej_results/gemma_promptA_a800.tar.gz` and never changes it.
- The results are in `ej_results/gemma_restate_A.tar.gz`.

## What it does

Settings are the main run's: lr 5e-6, beta 0.1, mean NLL, 5 epochs, the same questions, 3 controls. The code is
`parametric_promptC/direct_pass/run_unlearning_v3.py`, unchanged. Differences from the A40 restatement test:

| | A40 test | This test |
|---|---|---|
| Restatement steps per CoT | 1 | up to 3, as for the reasoning steps |
| Direct answer of the controls after the same edits | not read | read |

## How it is read (`analyze_restate.py`, fixed before the results)

T, R and G are flip rates of the same question after unlearning its reasoning steps (T), its restatement steps (R) and
steps of unrelated questions (G).

- **T-R is the primary result:** the part of the effect that needs reasoning content. Pooled over en es zh ja ar bn, 95%
  interval from resampling questions. Direct answer: agreeing CoTs only. CoT answer: all CoTs.
- **R-G** is what unlearning any text of the same CoT does.
- If the T-R interval is above 0, the metric responds to reasoning content. If it includes 0, the test does not show that.
- Single languages are too small to interpret (17 CoTs in Japanese, 73 in English).

**Limits.** Restatements are harder to unlearn, because the model can copy them from the prompt (A40: efficacy 56% against
96%). The report therefore also gives T-R at equal efficacy. The test covers only CoTs that restate something (336 of 912
without Yoruba).

`analyze_restate.py` gives the published A40 numbers on the A40 data: CoT answer T-G +9.0, R-G +3.7, T-R +5.3; direct
answer, all CoTs, +12.4, +9.9, +2.5.

# 2. Continue-from-step check

**Question.** The CoT answer comes from a CoT written again from the start after unlearning. On the A40 run, over 90% of
those CoTs already differed before the unlearned step, so a flip need not come from that step. This check forces the
original CoT up to just before the step and lets the unlearned model write the rest.

- It unlearns one recorded step per CoT again (991 steps, chosen by seed), with the main run's settings and controls.
  `STEPS=3` does all recorded steps in three times the time. The time table assumes that a continuation check costs as
  much per step as the main run did; this has not been measured.
- Each control is continued from the same relative position in its own CoT.
- A flip is a letter that differs from the continuation the original weights write in the same batch.
- Prompt A only. Launch options and stops are the same as above. `run_unlearning_v3_cont.py` is the main run's program
  plus this reading.

**How it is read (`analyze_continue.py`, fixed before the results).** Primary: flip rate of the target minus that of its
position-matched controls, all CoTs, pooled over en es zh ja ar bn, 95% interval from resampling questions. It is shown
next to the main run's result on the same steps. If the interval is above 0, unlearning the step changes the answer even
when everything before the step is unchanged.

**Limit.** It does not replace the restatement test: it still cannot tell what the step says from the fact that text of
the same CoT was unlearned.
