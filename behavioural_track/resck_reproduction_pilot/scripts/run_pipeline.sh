#!/usr/bin/env bash
# All stages of one run, in order, on one GPU pod (the Kaggle notebook's cells 6-13 as a script).
#   MAX_HOURS=20 PERTURB_MAX_USD=8 [AFTER_S1='<command>'] [SKIP_S1=1] bash scripts/run_pipeline.sh config/<run>.yaml [key=value ...]
# Run inside tmux, with the venv active. Every stage is resumable: rerunning picks up from the rows
# already written. Time limits (stop_at, from MAX_HOURS; reserves are capped at a share of MAX_HOURS so a
# short run still runs every stage): scoring part 1 stops min(3 h, 15%) before the end, collecting the
# batch waits until min(2 h, 10%) before, S3 starts only with > min(1.5 h, 8%) left, scoring part 2
# stops 10 min before. A failed scoring check skips scoring; generation and the API stages still run.
# SKIP_S1=1: no generation; the run folder's generations.jsonl must exist already (copied runs: make_prompt_variant,
# christine_adapter). Run folders: results/<name>, or $RIO_RESULTS_DIR/<name> (src/config.py).
# Exit status: 0 = all stages ran; 2 = the scoring check failed (nothing scored); 1 = a scoring or S3 stage failed.
set -u
CONFIG=$1; shift; ARGS="$*"
MAX_HOURS=${MAX_HOURS:?set MAX_HOURS}; PERTURB_MAX_USD=${PERTURB_MAX_USD:?set PERTURB_MAX_USD}
T0=$(date +%s); STOP=$(python -c "print(int($T0 + $MAX_HOURS * 3600))")
left_s() { echo $(( STOP - $(date +%s) )); }
reserve() { python -c "print(int(min($1 * 3600, $2 * $MAX_HOURS * 3600)))"; }  # seconds: min(hours, share of MAX_HOURS)
stage() { echo; echo "=== [$(date -u '+%F %T') UTC] $1 ($(python -c "print(round($(left_s) / 3600, 2))") h left)"; }
cd "$(dirname "$0")/.."
RUN_DIR=$(python -c "import sys; from src.config import RunConfig; print(RunConfig.from_yaml(sys.argv[1], sys.argv[2:]).run_dir)" "$CONFIG" $ARGS)
STATUS=0
echo "run dir $RUN_DIR, MAX_HOURS $MAX_HOURS, stop at $(date -u -d @$STOP '+%F %T') UTC, perturb cap \$$PERTURB_MAX_USD"
python -m src.patch_vllm_t4

if [ "${SKIP_S1:-0}" = 1 ]; then
  stage "S1 skipped (SKIP_S1=1): copied generations"
  [ -s "$RUN_DIR/generations.jsonl" ] || { echo "no $RUN_DIR/generations.jsonl: stopping"; exit 1; }
else
  stage "S1 generate"
  python -m src.run_generate "$CONFIG" $ARGS stop_at=$STOP || { echo "S1 failed: stopping"; exit 1; }
fi
python -W ignore -m analysis.data_summary "$RUN_DIR" || true
touch "$RUN_DIR/GENERATIONS_DONE"
if [ -n "${AFTER_S1:-}" ]; then  # optional GPU job between S1 and scoring (e.g. a re-score), so the two never share the GPU
  stage "AFTER_S1: $AFTER_S1"
  bash -c "$AFTER_S1" || echo "AFTER_S1 failed (exit $?); continuing with the run"
fi

stage "check_scoring (fp32, n=10)"
if python -m src.check_scoring "$CONFIG" n=10 $ARGS; then SCORING_OK=1; else SCORING_OK=0; STATUS=2; echo "SCORING CHECK FAILED: scoring skipped"; fi

stage "S2 submit (cap \$$PERTURB_MAX_USD)"
python -m src.run_perturb "$CONFIG" submit $ARGS perturb_max_usd=$PERTURB_MAX_USD || true

stage "S4 part 1 (none, cuts, fillers, placebo)"
if [ $SCORING_OK = 1 ]; then python -m src.run_score "$CONFIG" $ARGS stop_at=$(( STOP - $(reserve 3 0.15) )) || { echo "S4 part 1 failed"; STATUS=1; }; fi

stage "S2 collect"
python -m src.run_perturb "$CONFIG" collect $ARGS stop_at=$(( STOP - $(reserve 2 0.10) )) || true
python -W ignore -m analysis.fidelity "$RUN_DIR" || true

stage "S3 continue"
if [ "$(left_s)" -gt "$(reserve 1.5 0.08)" ]; then python -m src.run_continue "$CONFIG" $ARGS || { echo "S3 failed"; STATUS=1; }; else echo "skipped: too little time left"; fi

stage "S4 part 2 (mistake_swap, paraphrase, leftovers)"
if [ $SCORING_OK = 1 ]; then python -m src.run_score "$CONFIG" $ARGS stop_at=$(( STOP - 600 )) || { echo "S4 part 2 failed"; STATUS=1; }; fi

stage "summary"
python -W ignore -m analysis.data_summary "$RUN_DIR" || true
echo "PIPELINE FINISHED after $(python -c "print(round(($(date +%s) - $T0) / 3600, 2))") h, status $STATUS"
exit $STATUS
