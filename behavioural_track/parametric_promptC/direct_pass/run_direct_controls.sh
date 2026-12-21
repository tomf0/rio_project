#!/usr/bin/env bash
# Direct-answer controls for the FINISHED v3 main run (CHANGES row 78). Re-runs the unlearning of exactly the
# (question, step) pairs in each language's results.jsonl -- same flags, seeds, steps and retain samples as phase 2 --
# with nothing regenerated, and reads after every epoch the DIRECT answer (arms A, Cp, and Bp outside en: row 80) of the target and of every
# control-pool question (other subject, same group: the pool the regenerated controls were sampled from).
# Writes results_directctl.jsonl next to the main results (main files untouched), then analyze_direct_controls.py.
#   LANGS="en es zh ja ar bn yo" MAX_HOURS=14 nohup bash run_direct_controls.sh > /workspace/direct_controls.log 2>&1 &
# Re-running resumes. The pod is stopped at the end (AUTO_STOP=0 to keep it; not while another unlearning job runs). Same GPU type as the main run is best: the re-run's target flips are compared with the
# main run's (reproduction.csv), which only matches exactly when the arithmetic is the same.
set -u
cd "$(dirname "$0")"
python -c "import datasets, pandas, wtpsplit, transformers" 2>/dev/null || bash setup.sh
unset HF_HOME
export PYTHONUNBUFFERED=1
OUT=${OUT:-/workspace/results_v3_fixed}
MAX_HOURS=${MAX_HOURS:-14}
LANGS=${LANGS:-"en es zh ja ar bn yo"}
MATCH_LANGS=${MATCH_LANGS:-"en es zh ja ar bn"}
MODEL=${MODEL:-"google/gemma-3-4b-it"}
DIRECT_ARMS=${DIRECT_ARMS:-"A Cp Bp"}  # CHANGES row 80: Bp (English prefill) beside Cp (native prefill); en reads A Cp (there Bp = Cp).
# Row 81: add Bt (English back-translation of the native prefill) with DIRECT_ARMS="A Cp Bp Bt"; en never reads Bt
DCTL_N=${DCTL_N:-}   # CHANGES row 79: e.g. DCTL_N=3 reads only the regenerated controls (~9 per question); empty = whole pool
DEADLINE=$(python -c "import time; print(time.time() + $MAX_HOURS*3600)")

# Stop the pod when this script ends (AUTO_STOP=0 to keep it running). Not while another unlearning job (e.g. the
# restatement arm) is still running on this pod: then that job's own script is left to stop it.
stop_pod() {
  if [ "${AUTO_STOP:-1}" != "1" ] || [ -z "${RUNPOD_POD_ID:-}" ]; then return; fi
  if pgrep -f "run_unlearning_v3.py" > /dev/null; then
    echo "Another run_unlearning_v3.py is still running on this pod: NOT stopping the pod."; return
  fi
  echo "Stopping pod $RUNPOD_POD_ID $(date)"; runpodctl stop pod $RUNPOD_POD_ID
}
trap stop_pod EXIT

echo "=== Direct-answer controls ($LANGS) $(date) ==="
for LANG in $LANGS; do
  ARMS="$DIRECT_ARMS"; [ "$LANG" = "en" ] && ARMS=$(echo $DIRECT_ARMS | tr ' ' '\n' | grep -vxE 'Bp|Bt' | tr '\n' ' ')
  python run_unlearning_v3.py --lang $LANG --model $MODEL --out_root $OUT --deadline $DEADLINE \
    --n_base_cots_per_subject ${N_BASE:-50} --fixed_shape_cots --require_cached_cots --lr ${LR:-5e-6} \
    --npo_beta ${BETA:-0.1} --forget_reduction mean --steps_per_cot ${STEPS:-3} \
    --targets matched --targets_matched_langs $MATCH_LANGS --targets_per_subject ${PER_SUBJECT:-19} \
    --direct_only --steps_from_results --direct_controls pool --direct_arms $ARMS ${DCTL_N:+--dctl_per_step $DCTL_N} \
    2>&1 | tee -a $OUT/log_directctl_$(basename $MODEL)_$LANG.txt
  code=${PIPESTATUS[0]}
  if [ $code -eq 3 ]; then echo "Deadline reached, stopping (re-run to resume)."; break; fi
  if [ $code -ne 0 ]; then echo "Direct controls $LANG failed (exit $code); continuing with the next one."; fi
done
python analyze_direct_controls.py --out_root $OUT 2>&1 | tee $OUT/analysis/direct_controls_log.txt
