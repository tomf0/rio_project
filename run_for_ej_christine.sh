#!/usr/bin/env bash
# CHRISTINE'S VERSION of Tom's run_for_ej.sh (21 Dec 2026); Tom's original is unchanged. Instructions: README_christine.md.
# Differences: per-pod VENV/markers/logs so several pods can share one volume (OUT, LANGS, ALL_LANGS); 51 h estimate.
# The Qwen job is Tom's, unchanged.
# Both follow-up runs for the RIO "language of reasoning" paper, from a fresh clone:
#
#   git clone https://github.com/tomf0/rio_project && cd rio_project && bash run_for_ej_christine.sh
#
#   bash run_for_ej_christine.sh qwen    Tom's run only:       Qwen3-4B, reasoning rewritten with \boxed{C} in the prompt
#   bash run_for_ej_christine.sh gemma   Christine's run only: Gemma-3-4B unlearning with \boxed{C} in the prompt
#   bash run_for_ej_christine.sh         both: side by side with two or more GPUs (Gemma uses all but the first), otherwise qwen first, then gemma
#   bash run_for_ej_christine.sh test    a quick check of both (about 1 h on a fresh machine, mostly installing); stops by itself
#
# Needs about 80 GB of disk. Re-running the same line resumes. Results and logs go to ej_results/.
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=0   # Runpod images turn this on, but hf_transfer is not installed in our environments
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PILOT=$ROOT/behavioural_track/resck_reproduction_pilot
GEMMA_RUN=$ROOT/behavioural_track/parametric_promptC/run.sh   # Christine's entry point
OUT=${OUT:-$ROOT/ej_results}
PYTHON=${PYTHON:-python3}
WHAT=${1:-both}
mkdir -p "$OUT"
say() { echo "[$(date -u '+%F %T') UTC] $*" | tee -a "$OUT/run.log"; }

run_qwen() (   # $1 = test: stop after the short test
  set -euo pipefail
  cd "$PILOT"
  export RIO_RESULTS_DIR=$OUT PYTHONUNBUFFERED=1
  local cfg=config/qwen3_4b_genC.yaml smoke="name=qwen3_4b_genC_smoke n_per_subtask=1"
  say "qwen: installing (log: $OUT/qwen_pip.log)"
  [ -x "$OUT/venv_qwen/bin/python" ] || "$PYTHON" -m venv "$OUT/venv_qwen"
  # shellcheck disable=SC1091
  source "$OUT/venv_qwen/bin/activate"
  pip install -q -r requirements.txt > "$OUT/qwen_pip.log" 2>&1 || { tail -20 "$OUT/qwen_pip.log"; return 1; }
  if [ ! -e "$OUT/qwen_smoke_ok" ]; then
    say "qwen: short test on 64 questions"
    # shellcheck disable=SC2086
    python -m src.run_generate $cfg $smoke
    # shellcheck disable=SC2086
    python -m src.check_scoring $cfg n=4 $smoke
    # shellcheck disable=SC2086
    python -m src.run_score $cfg $smoke
    [ -s "$OUT/qwen3_4b_genC_smoke/scores.jsonl" ] || { say "qwen: the short test wrote no scores"; return 1; }
    touch "$OUT/qwen_smoke_ok"
  fi
  if [ "${1:-}" = test ]; then say "qwen: TEST PASSED"; exit 0; fi
  say "qwen 1/3: generating (about 4 h on an A40)"
  python -m src.run_generate $cfg
  say "qwen 2/3: checking the scorer"
  python -m src.check_scoring $cfg n=10
  say "qwen 3/3: scoring (about 1.5 h on an A40)"
  python -m src.run_score $cfg
  tar -czf "$OUT/qwen3_4b_genC.tar.gz" -C "$OUT" qwen3_4b_genC
  touch "$OUT/qwen_DONE"
  say "qwen: DONE. Please send back $OUT/qwen3_4b_genC.tar.gz"
)

run_gemma() (   # $1 = test: one language, 16 CoTs, 8 unlearned steps
  set -euo pipefail
  [ -f "$GEMMA_RUN" ] || { say "gemma: $GEMMA_RUN is missing"; return 1; }
  [ -n "${HF_TOKEN:-}" ] || { say "gemma: set HF_TOKEN first (Gemma is gated), then run: bash run_for_ej_christine.sh gemma"; return 1; }
  export VENV=${VENV:-$OUT/venv_gemma}   # several pods on one volume: give each its own (e.g. VENV=/root/venv_gemma)
  if [ "${1:-}" = test ]; then
    say "gemma: short test (English, 8 unlearned steps)"
    OUT="$OUT/gemma_test" LANGS=en MATCH_LANGS=en N_BASE=2 PER_SUBJECT=1 STEPS=1 bash "$GEMMA_RUN"
    say "gemma: TEST PASSED"; exit 0
  fi
  say "gemma: starting (about 51 h on one A40, less with more GPUs; behavioural_track/parametric_promptC/README.md)"
  OUT="$OUT/gemma_promptC" bash "$GEMMA_RUN"
  touch "$OUT/$(tag gemma)_DONE"
  if [ -e "$OUT/gemma_promptC.tar.gz" ]; then say "gemma: DONE. Please send back $OUT/gemma_promptC.tar.gz"
  else say "gemma: this pod's languages are done; the pod that finishes last writes $OUT/gemma_promptC.tar.gz"; fi
)

tag() {  # gemma split over pods (LANGS set): one marker and log per pod
  case $1 in gemma*) [ -n "${LANGS:-}" ] && { echo "$1_${LANGS// /-}"; return; };; esac; echo "$1"
}
step() {  # $1 = qwen | gemma | qwen_test | gemma_test: runs it with its own log; a failure never stops the other run
  if [ -e "$OUT/$(tag "$1")_DONE" ]; then say "$1: already done"; return 0; fi
  # a separate bash process, so that a failed stage really stops this run (set -e is ignored inside "x || y")
  local rc=0
  bash "$ROOT/run_for_ej_christine.sh" "_$1" 2>&1 | tee -a "$OUT/$(tag "$1").log" || rc=$?
  [ $rc -eq 0 ] || say "$1: FAILED (exit $rc). Log: $OUT/$(tag "$1").log"
  return $rc
}

case $WHAT in _qwen) run_qwen; exit;; _gemma) run_gemma; exit;;
  _qwen_test) run_qwen test; exit;; _gemma_test) run_gemma test; exit;; esac   # called by step()

command -v nvidia-smi >/dev/null || { say "no NVIDIA GPU found"; exit 1; }
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || gpus=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .)
all=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
first=$(cut -d, -f1 <<< "$all"); rest=$(cut -d, -f2- <<< "$all")

case $WHAT in
  qwen) CUDA_VISIBLE_DEVICES=$first step qwen;;
  gemma) CUDA_VISIBLE_DEVICES=$all step gemma;;   # shares its languages out over every GPU
  test)
    rc=0
    ( CUDA_VISIBLE_DEVICES=$first step qwen_test ) || rc=1
    ( CUDA_VISIBLE_DEVICES=$first step gemma_test ) || rc=1
    [ $rc -eq 0 ] && say "ALL TESTS PASSED" || say "A TEST FAILED: send the lines above"
    exit $rc;;
  both)
    rc=0
    if [ "$gpus" -ge 2 ]; then
      say "$gpus GPUs: both runs side by side"
      CUDA_VISIBLE_DEVICES=$first step qwen & a=$!
      CUDA_VISIBLE_DEVICES=$rest step gemma & b=$!
      wait $a || rc=1; wait $b || rc=1
    else
      say "one GPU: qwen first, then gemma"
      ( CUDA_VISIBLE_DEVICES=$first step qwen ) || rc=1
      ( CUDA_VISIBLE_DEVICES=$first step gemma ) || rc=1
    fi
    exit $rc;;
  *) echo "usage: bash run_for_ej_christine.sh [qwen | gemma | test]"; exit 2;;
esac
