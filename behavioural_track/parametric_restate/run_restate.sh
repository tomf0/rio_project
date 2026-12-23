#!/usr/bin/env bash
# Restatement test on the finished A800 runs (Gemma-3-4B unlearning). README.md in this folder explains it.
#
#   HF_TOKEN=... bash run_restate.sh test      English, stops after about 30 min: checks this machine and the settings
#   HF_TOKEN=... bash run_restate.sh           the whole test on the prompt A run (README.md: time and cost)
#   HF_TOKEN=... RUN=C bash run_restate.sh     the same on the prompt C run (optional)
#
# For every CoT that restates an answer option or part of the question, it unlearns up to STEPS (3) of those steps, the
# ones the main run recorded and left out, with the main run's settings, and reads the same outcomes: the regenerated
# CoT of the target and 3 controls, and the direct answer (arms A, Cp) of the target and the same 3 controls.
#   bash run_restate.sh merge a.tar.gz b.tar.gz   joins the results of several pods and runs the analysis (no GPU)
# JOBS_PER_GPU=2 runs two languages at once on each GPU. LANGS="ar es bn en zh ja" leaves out Yoruba, which the pooled
# results do not use. AUTO_STOP=1 stops the RunPod pod when everything has finished.
# The main run's files are copied to a new folder and never changed. Languages are shared out over CUDA_VISIBLE_DEVICES.
# Running the same line again resumes. Must run on the machine type of the main run: the script checks this.
# CHECK=cont (set by run_continue.sh) runs the continue-from-step check instead, with the same preparation.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:-full}
case $MODE in full|test) ;; merge) shift;; *) echo "usage: bash run_restate.sh [test | merge FILES]"; exit 2;; esac
RUN=${RUN:-A}
case $RUN in
  A) TAR=$ROOT/ej_results/gemma_promptA_a800.tar.gz;;
  C) TAR=$ROOT/ej_results/gemma_promptC.tar.gz;;
  *) echo "RUN must be A or C"; exit 2;;
esac
CHECK=${CHECK:-restate}
case $CHECK in
  restate) NAME="restatement test";;
  cont) NAME="continue-from-step check"; [ "$RUN" = A ] || { echo "run_continue.sh is for the prompt A run only"; exit 2; };;
  *) echo "CHECK must be restate or cont"; exit 2;;
esac
OUT=${OUT:-$ROOT/ej_results/gemma_${CHECK}_$RUN}
ALL="ar es bn yo en zh ja"
LANGS=${LANGS:-$ALL}   # longest first, so that several GPUs finish at about the same time
if [ "$CHECK" = cont ]; then STEPS=${STEPS:-1}   # the main run's steps per CoT to unlearn again (1 to 3)
else STEPS=${STEPS:-3}; fi               # restatement steps per CoT (the A40 arm used 1)
VENV=${VENV:-$OUT/venv}                  # VENV=<the main run's venv> skips the installation
PYTHON=${PYTHON:-python3}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # the A800 runs used torch 2.8.0+cu128
MODEL=google/gemma-3-4b-it; M=gemma-3-4b-it
[ "$MODE" = merge ] || : "${HF_TOKEN:?Gemma is gated: set HF_TOKEN}"
export HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1
export HF_HUB_CACHE=${HF_HUB_CACHE_GEMMA:-$HOME/.cache/hf_gemma/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE_GEMMA:-$HOME/.cache/hf_gemma/datasets}
unset HF_HOME
RES=$OUT/results
if [ "$MODE" = test ]; then RES=$OUT/results_test; LANGS=en; fi
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
SEND=$ROOT/ej_results/gemma_${CHECK}_$RUN.tar.gz
if [ "$MODE" = full ] && [ "$LANGS" != "$ALL" ]; then SEND=${SEND%.tar.gz}_${LANGS// /-}.tar.gz; fi
mkdir -p "$OUT"

# 1. A copy of the main run's results, and the code with the main run's prompt
if [ ! -e "$RES/copied_ok" ]; then
  mkdir -p "$RES"
  tar -xzf "$TAR" -C "$RES" --strip-components=1
  touch "$RES/copied_ok"
fi
analyse() {
  if [ "$CHECK" = cont ]; then
    python "$HERE/analyze_continue.py" --cont_root "$RES/$M" --main_root "$RES/$M" --out "$RES/analysis/continue_from_step" \
      | tee "$RES/analysis/continue_report.txt"
  else
    python "$HERE/analyze_restate.py" --out_root "$RES" | tee "$RES/analysis/restatement_report.txt"
  fi
}
if [ "$MODE" = merge ]; then
  [ $# -gt 0 ] || { echo "merge needs the .tar.gz files of the pods"; exit 2; }
  for t in "$@"; do tar -xzf "$t" -C "$RES" --wildcards "$M/*/results_$CHECK.jsonl"; done
  wc -l "$RES/$M"/*/results_"$CHECK".jsonl
  if [ -x "$VENV/bin/python" ]; then source "$VENV/bin/activate"; else python() { "$PYTHON" "$@"; }; fi
  analyse; exit 0
fi
CODE=$OUT/code
if [ ! -e "$CODE/ready" ]; then
  rm -rf "$CODE"; cp -r "$ROOT/behavioural_track/parametric_promptC/direct_pass" "$CODE"
  if [ "$RUN" = C ]; then sed -i 's/\\boxed{A}/\\boxed{C}/' "$CODE"/prompts/??.yaml; fi
  for l in en es zh ja ar bn yo; do
    [ "$(grep -oF "\\boxed{$RUN}" "$CODE/prompts/$l.yaml" | wc -l)" -eq 1 ] \
      || { echo "STOP: $CODE/prompts/$l.yaml does not have exactly one \\boxed{$RUN}"; exit 1; }
  done
  if [ "$CHECK" = cont ]; then cp "$HERE/run_unlearning_v3_cont.py" "$CODE/run_unlearning_v3.py"; fi
  touch "$CODE/ready"
fi
for l in en es zh ja ar bn yo; do
  for f in cots.jsonl cots_done.json gen_shape.json noise_floor.json results.jsonl; do
    [ -s "$RES/$M/$l/$f" ] || { echo "STOP: $RES/$M/$l/$f is missing"; exit 1; }
  done
done

# 2. The environment of the main run
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if ! python -c "import torch, transformers, datasets, wtpsplit, pandas" 2>/dev/null; then
  echo "installing torch 2.8.0 and the pinned packages (log: $OUT/pip.log)"
  "$PYTHON" -m zipfile -e "$ROOT/behavioural_track/partner_kit_v3.zip" "$OUT/kit"
  { pip install -q torch==2.8.0 --index-url "$TORCH_INDEX" \
    && pip install -q -r "$OUT/kit/partner_kit_v3/env/requirements_pinned.txt"; } > "$OUT/pip.log" 2>&1 \
    || { tail -20 "$OUT/pip.log"; exit 1; }
fi
python - "$RES/$M/en/gen_shape.json" <<'PY'
import json, os, sys, torch, transformers
ref = json.load(open(sys.argv[1]))["env"]
if not torch.cuda.is_available():
    sys.exit("STOP: no CUDA GPU visible to torch")
now = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "transformers": transformers.__version__, "cuda": torch.version.cuda}
print("main run:", ref); print("now:     ", now)
# The A800 is an A100 with a slower link BETWEEN GPUs; this program uses one GPU, so the A100 SXM 80GB may be used.
# The check of the CoTs (step 3) still decides whether it reproduces the main run.
if ref["gpu"] == "NVIDIA A800-SXM4-80GB" and now["gpu"] == "NVIDIA A100-SXM4-80GB":
    print("A100 SXM 80GB in place of the A800: allowed"); now["gpu"] = ref["gpu"]
diff = [k for k in ref if ref[k] != now.get(k)]
if diff and os.environ.get("ALLOW_ENV_DIFF") != "1":
    sys.exit(f"STOP: {diff} differ from the main run (ALLOW_ENV_DIFF=1 goes on; the check of the CoTs then decides)")
PY

# 3. The arm. run_unlearning_v3.py first regenerates 4 base CoTs per language with the original weights and stops
#    (exit 4) unless the texts are identical to the main run's.
DEADLINE=$(python -c "import time; print(time.time() + 3600 * ${MAX_HOURS:-96})")
[ "$MODE" = test ] && DEADLINE=$(python -c "import time; print(time.time() + 60 * ${TEST_MIN:-30})")
if [ "$CHECK" = cont ]; then
  ARM=(--steps_per_cot 3 --steps_from_results --recorded_steps_per_cot "$STEPS" --cont_readout only --direct_controls none)
else
  ARM=(--step_pool restatements --restate_from_results --steps_per_cot "$STEPS" --direct_controls pool --dctl_per_step 3)
fi
run_lang() {   # $1 = GPU, $2 = language
  local rc=0
  (cd "$CODE" && CUDA_VISIBLE_DEVICES=$1 python run_unlearning_v3.py --lang "$2" --model $MODEL --out_root "$RES" \
    --deadline "$DEADLINE" --n_base_cots_per_subject 50 --fixed_shape_cots --require_cached_cots \
    --spec_epochs ends --lr 5e-6 --npo_beta 0.1 --forget_reduction mean --epochs 5 --n_controls 3 \
    --targets matched --targets_matched_langs en es zh ja ar bn --targets_per_subject 19 \
    --direct_arms A Cp "${ARM[@]}") >> "$RES/log_${CHECK}_$2.txt" 2>&1 || rc=$?
  if [ "$MODE" = test ] && [ $rc -eq 3 ]; then rc=0; fi
  case $rc in
    0) echo "$2: finished";;
    3) echo "$2: MAX_HOURS reached; run the same line again to resume";;
    4) echo "$2: STOPPED, this machine does not reproduce the main run's CoTs ($RES/log_${CHECK}_$2.txt)";;
    *) echo "$2: FAILED, exit $rc ($RES/log_${CHECK}_$2.txt)";;
  esac
  return $rc
}
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
one=("${gpus[@]}"); for ((j = 1; j < JOBS_PER_GPU; j++)); do gpus+=("${one[@]}"); done   # each entry is one worker
read -ra langs <<< "$LANGS"
echo "=== $NAME, prompt $RUN, $LANGS on ${#one[@]} GPU(s), $JOBS_PER_GPU at a time $(date) ==="
pids=()
for ((g = 0; g < ${#gpus[@]} && g < ${#langs[@]}; g++)); do
  (rc=0; for ((i = g; i < ${#langs[@]}; i += ${#gpus[@]})); do run_lang "${gpus[$g]}" "${langs[$i]}" || rc=1; done; exit $rc) &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "Not complete: see the lines above"; exit 1; }

if [ "$MODE" = test ]; then
  [ -s "$RES/$M/en/results_$CHECK.jsonl" ] || { echo "TEST FAILED: no step was finished ($RES/log_${CHECK}_en.txt)"; exit 1; }
  grep -E "Resume check|^--(restate|steps)_from_results|^Continue-from-step|step [0-9]+/" "$RES/log_${CHECK}_en.txt" | tail -8
  echo "TEST PASSED"; exit 0
fi

# 4. Analysis and the file to send back
analyse
tar -czf "$SEND" -C "$RES" analysis \
  $(cd "$RES" && ls $M/*/results_$CHECK.jsonl $M/*/skipped_$CHECK.jsonl log_${CHECK}_*.txt 2>/dev/null)
echo "Done: $SEND"
if [ "${AUTO_STOP:-0}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then echo "stopping this pod"; runpodctl stop pod "$RUNPOD_POD_ID"; fi
