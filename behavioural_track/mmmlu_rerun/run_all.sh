#!/usr/bin/env bash
# Full RERUN (Resck CoT prompts, 1024 tokens, Redux-ok questions): every language x model, with a hard time budget.
#   LR=5e-6 MAX_HOURS=24 bash run_all.sh    (default LR 5e-6, chosen in the lr check)
# Languages are the OUTER loop, so if the budget runs out you still have both models for
# the languages that finished. Re-running resumes where it stopped (finished steps are skipped).
# AUTO_STOP=1 (default) stops this pod when everything is done or the budget is reached,
# so it cannot keep billing GPU time overnight. The /workspace volume and results are kept.
set -u
cd "$(dirname "$0")"
# Packages live on the container disk, which is wiped when the pod is stopped: reinstall if missing
python -c "import datasets, pandas, wtpsplit, transformers" 2>/dev/null || bash setup.sh
# Model/dataset cache on the local container disk (default ~/.cache/huggingface), NOT the /workspace
# network volume: a Gemma file came out empty there. It is re-downloaded after a pod stop (~5 min).
unset HF_HOME
OUT=${OUT:-/workspace/results_rerun}   # new folder: the old run's results stay untouched
MAX_HOURS=${MAX_HOURS:-24}
LANGS=${LANGS:-"en es zh ja ar bn yo"}   # 7 languages this run (id left out; partner uses sw, which SaT cannot split)
MODELS=${MODELS:-"google/gemma-3-4b-it"}   # also supported: meta-llama/Llama-3.2-3B-Instruct Qwen/Qwen3-4B-Instruct-2507
DEADLINE=$(python -c "import time; print(time.time() + $MAX_HOURS*3600)")
mkdir -p $OUT
for LANG in $LANGS; do
  for MODEL in $MODELS; do
    echo "=== $MODEL / $LANG  ($(date)) ==="
    python run_unlearning.py --model $MODEL --lang $LANG --out_root $OUT --deadline $DEADLINE --lr ${LR:-5e-6} \
      2>&1 | tee -a $OUT/log_$(basename $MODEL)_$LANG.txt
    code=${PIPESTATUS[0]}
    if [ $code -eq 3 ]; then echo "Budget reached, stopping."; break 2; fi
    if [ $code -ne 0 ]; then echo "Run $MODEL / $LANG failed (exit $code); continuing with the next one."; fi
  done
done
python analyze.py --out_root $OUT 2>&1 | tee $OUT/analysis_log.txt
if [ "${AUTO_STOP:-1}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "Stopping pod $RUNPOD_POD_ID"; runpodctl stop pod $RUNPOD_POD_ID
fi
