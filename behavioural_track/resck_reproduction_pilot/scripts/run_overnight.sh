#!/usr/bin/env bash
# Unsupervised Phase B on one Runpod A40 (docs/run_brief_15dec.md): every job in Tom's order, then the pod stops itself.
#
#   bash scripts/run_overnight.sh --check    preflight, in the foreground: checks only; runs nothing, stops nothing
#   bash scripts/run_overnight.sh --start    preflight, then relaunches itself as --run under setsid + nohup (detached
#                                            from the terminal and the agent's session) and prints the PID and log paths
#   bash scripts/run_overnight.sh --run      the run itself (what --start launches)
#   DRY_RUN=1 ...                            every stop command is PRINTED instead of run (tests on the Mac); a printed
#                                            stop then simulates the pod going away: no further step starts
#
# Order (Tom, 15 Dec): smoke tests of every new path, then match13 (A7), christine (A6), reversed (A3), qwen (A2),
# exampleB/C/D (A4), regen_placebo (A5). A job whose smoke test fails, or that errors, is skipped and logged; the script
# moves on. Every job is resumable: --start again after a stop and finished jobs are skipped, the rest pick up from
# their rows (scripts/run_pipeline.sh).
# Qwen's cap (Tom, 15 Dec): max_new_tokens 2,048, the same as Gemma, whatever the smoke test shows. The smoke test
# generates 24 items per language and SUMMARY.md reports their cap-hit rate per language (analysis/overnight_checks.py
# cap; also counts traces that repeat the trigger); the full run's rates are in the qwen job's headline table.
# Results: $OUT/results/<run> (RIO_RESULTS_DIR; src/config.py), on the persistent volume, in Tom's own folder.
# Stops (all write SUMMARY.md first, then `runpodctl pod stop $RUNPOD_POD_ID`):
#   - on exit, whatever the reason (trap EXIT);
#   - watchdog: no log written for WATCHDOG_S (45 min);
#   - hard stop: HARD_STOP_S (22 h) after launch.
# SUMMARY.md is rewritten after every job: jobs and statuses, Qwen's smoke-test cap-hit rates, each job's headline counts
# (valid, cap-hit, capped-but-valid, compliance, repeated trigger, letter mass with and without reasoning), checksums.
# Trail fix (Tom, 16 Dec): JOBS="gemma_trailfix qwen_trailfix" re-scores model 1's and model 2's CoTs with a fixed
# "\n\n" before \boxed{ (config/runpod_*_trailfix.yaml; QWEN_SRC = model 2's run folder on the volume).
# Environment: OUT (default /workspace/tom/overnight_15dec), HARD_STOP_S, WATCHDOG_S, WATCHDOG_POLL_S, JOBS, QWEN_SRC,
# QWEN_MAX_USD (8), CHRISTINE_MAX_USD (4): caps on each Haiku batch's estimate (run_perturb submits only below it).
# Qwen examples (Tom, 17 Dec): JOBS="qwen_edits qwen_exampleB qwen_exampleC qwen_exampleD" re-scores model 2's CoTs with
# the fixed trail: qwen_edits = paraphrase + mistake_swap under \boxed{A}; qwen_exampleX = none, early_tok_0,
# early_tok_1/3, filler_tok, paraphrase under \boxed{X}. Scoring only (score_only: no S1-S3); the edit texts are
# QWEN_SRC's continuations.jsonl / perturbations.jsonl, copied into each run folder (copy_edits), never regenerated.
# The preflight refuses to start unless /workspace is its own mount (a volume disk or a network volume): on a pod
# without one, /workspace is the container disk and every result is wiped when the pod stops (16 Dec).
# Japanese copying test (Tom, 17 Dec; run brief Phase D): JOBS="jaswap_jaEN_A jaswap_jaEN_D jaswap_enJA_A jaswap_enJA_D
# jaswap_jaRW_A jaswap_jaRW_D": model 1's ja or en CoTs under another instruction paragraph (src/make_instruction_swap.py;
# jaEN = ja traces + English instructions, enJA = en traces + Japanese, jaRW = ja traces + reworded Japanese) and
# \boxed{A|D}, fixed "\n\n" trail, scoring only. Usually launched by scripts/bootstrap_pod.sh.
# STOP_DELAY_S (default 0): after ALL_DONE, SUMMARY.md and CHECKSUMS.sha256 are written at once and the pod stops only
# STOP_DELAY_S later (time to download), logging a heartbeat every <= 5 min so the watchdog does not fire.
# Phase E "genC" (Tom, 17 Dec): JOBS="gemma_edits gemma_exampleC_fix genC" (in this order). gemma_edits =
# gemma3_4b_trailfix_edits (A traces, A prompt: paraphrase, mistake_swap) and gemma_exampleC_fix (A traces, C prompt:
# none, early_tok_0, 1/3, filler_tok, filler_char, paraphrase, mistake_swap) are scoring only, with gemma3_4b_main's
# edit texts copied in (continuations/perturbations from GEMMA_SRC on the volume, perturb_exclude from the clone).
# genC = gemma3_4b_genC: the full pipeline under \boxed{C} (new CoTs, new Haiku edits below GENC_MAX_USD, default $4,
# new continuations). Fixed "\n\n" trail throughout.
# Keys (HF_TOKEN, ANTHROPIC_API_KEY) come from the environment; this script never prints them.
set -u
MODE=${1:---run}
PILOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PILOT"
OUT=${OUT:-/workspace/tom/overnight_15dec}
export RIO_RESULTS_DIR=$OUT/results
RES=$RIO_RESULTS_DIR
LOG=$OUT/overnight.log
SUMMARY=$OUT/SUMMARY.md
LOGS=$OUT/logs
STATUS=$OUT/status
DRY_RUN=${DRY_RUN:-0}
HARD_STOP_S=${HARD_STOP_S:-79200}      # 22 h
WATCHDOG_S=${WATCHDOG_S:-2700}         # 45 min
WATCHDOG_POLL_S=${WATCHDOG_POLL_S:-60}
USD_PER_H=0.59
STOP_DELAY_S=${STOP_DELAY_S:-0}        # wait this long after ALL_DONE before stopping (download window)
STOP_MARGIN_H=${STOP_MARGIN_H:-0.4}    # a job's time limit ends this long before the hard stop
MIN_JOB_H=${MIN_JOB_H:-0.5}            # a job with less time than this left is skipped
JOBS=${JOBS:-"match13 christine reversed qwen exampleB exampleC exampleD regen_placebo"}
PY=${PY:-python}
export PYTHONUNBUFFERED=1                                         # job logs grow as they run (the watchdog reads them)
M1=$PILOT/results/gemma3_4b_main                                  # model 1's generations (in git)
QWEN_SRC=${QWEN_SRC:-/workspace/tom/overnight_15dec/results/qwen3_4b_main}   # model 2's generations (on the volume)
GEMMA_SRC=${GEMMA_SRC:-/workspace/tom/inputs/gemma3_4b_main}       # model 1's edit texts (on the volume)
KIT_ZIP=$PILOT/../partner_kit_v3.zip                              # Christine's kit (in git)
KIT=$OUT/partner_kit_v3_unzipped/partner_kit_v3
[ -z "${RUNPOD_POD_ID:-}" ] && [ -r /etc/rp_environment ] && . /etc/rp_environment   # Runpod's env, if a shell lost it

# ---------------------------------------------------------------- small helpers
now() { date -u '+%F %T'; }
log() { echo "[$(now) UTC] $*" | tee -a "$LOG"; }
mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }       # GNU (pod) or BSD (Mac)
sha() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
limit() { if command -v timeout >/dev/null; then timeout "$@"; else shift; "$@"; fi; }  # limit <secs> cmd ...
kill_tree() {  # the process, then its descendants (parent first, so no shell is left to report the killed child)
  local kids c; kids=$(pgrep -P "$1" 2>/dev/null); kill -TERM "$1" 2>/dev/null
  for c in $kids; do kill_tree "$c"; done
}
hours_since() { awk -v a="$1" -v b="$(date +%s)" 'BEGIN { printf "%.2f", (b - a) / 3600 }'; }

cfg_of() { case $1 in
  match13) echo config/runpod_gemma3_4b_match13.yaml;; reversed) echo config/runpod_gemma3_4b_reversed.yaml;;
  qwen) echo config/runpod_qwen3_4b_main.yaml;; exampleB|exampleC|exampleD) echo "config/runpod_gemma3_4b_$1.yaml";;
  christine) echo config/runpod_christine_bf16.yaml;; regen_placebo) echo config/runpod_gemma3_4b_regen_placebo.yaml;;
  gemma_trailfix) echo config/runpod_gemma3_4b_trailfix.yaml;; qwen_trailfix) echo config/runpod_qwen3_4b_trailfix.yaml;;
  qwen_edits) echo config/runpod_qwen3_4b_trailfix_edits.yaml;;
  qwen_exampleB|qwen_exampleC|qwen_exampleD) echo "config/runpod_qwen3_4b_${1#qwen_}.yaml";;
  jaswap_*) echo "config/runpod_gemma3_4b_$1.yaml";;
  gemma_edits) echo config/runpod_gemma3_4b_trailfix_edits.yaml;;
  gemma_exampleC_fix) echo config/runpod_gemma3_4b_exampleC_fix.yaml;; genC) echo config/runpod_gemma3_4b_genC.yaml;;
  esac; }
run_of() { case $1 in
  match13) echo gemma3_4b_match13;; reversed) echo gemma3_4b_reversed;; qwen) echo qwen3_4b_main;;
  exampleB|exampleC|exampleD) echo "gemma3_4b_$1";; christine) echo christine_bf16;;
  regen_placebo) echo gemma3_4b_regen_placebo;; gemma_trailfix) echo gemma3_4b_trailfix;;
  qwen_trailfix) echo qwen3_4b_trailfix;; qwen_edits) echo qwen3_4b_trailfix_edits;;
  qwen_exampleB|qwen_exampleC|qwen_exampleD) echo "qwen3_4b_${1#qwen_}";; jaswap_*) echo "gemma3_4b_$1";;
  gemma_edits) echo gemma3_4b_trailfix_edits;; gemma_exampleC_fix) echo gemma3_4b_exampleC_fix;; genC) echo gemma3_4b_genC;;
  esac; }
budget_h() { case $1 in    # each job's time limit (estimate x ~1.5); never past the hard stop
  match13) echo 2;; reversed) echo 4;; qwen) echo 14;; exampleB|exampleC|exampleD) echo 2;; christine) echo 4;;
  regen_placebo) echo 2.5;; gemma_trailfix) echo 3;; qwen_trailfix) echo 3.5;; qwen_edits) echo 2.75;;
  qwen_exampleB|qwen_exampleC|qwen_exampleD) echo 3;; jaswap_*) echo 0.75;;
  gemma_edits) echo 2.25;; gemma_exampleC_fix) echo 3.5;; genC) echo 6.5;; *) echo 1;; esac; }
usd_of() { case $1 in qwen) echo "${QWEN_MAX_USD:-8}";; christine) echo "${CHRISTINE_MAX_USD:-4}";;
  genC) echo "${GENC_MAX_USD:-4}";; *) echo 0;; esac; }
smoke_of() { case $1 in exampleC|exampleD) echo exampleB;; qwen_exampleC|qwen_exampleD) echo qwen_exampleB;;
  jaswap_*) echo jaswap;; *) echo "$1";; esac; }   # A4 shares exampleB's smoke test; Qwen's C and D share qwen_exampleB's

set_status() { printf '%s\t%s\t%s\n' "$2" "$3" "$4" > "$STATUS/$1"; }   # name state hours note
state_of() { [ -f "$STATUS/$1" ] && cut -f1 "$STATUS/$1" || echo "not reached"; }
field_of() { [ -f "$STATUS/$1" ] && cut -f"$2" "$STATUS/$1" || echo ""; }

# ---------------------------------------------------------------- stopping the pod
stop_pod() {  # $1 = why
  log "STOP ($1)"
  if [ "$DRY_RUN" = 1 ]; then
    [ -e "$OUT/.pod_stopped" ] && return 0
    log "DRY RUN: runpodctl pod stop ${RUNPOD_POD_ID:-<pod id>}"
    touch "$OUT/.pod_stopped"   # simulate the pod going away: no further step starts, the test jobs end
    return 0
  fi
  local id=${RUNPOD_POD_ID:?RUNPOD_POD_ID is not set}
  runpodctl pod stop "$id" >> "$LOG" 2>&1 && return 0
  runpodctl stop pod "$id" >> "$LOG" 2>&1 && return 0          # older runpodctl syntax
  if [ -n "${RUNPOD_API_KEY:-}" ]; then                           # REST v2 fallback (pod-scoped key, never printed)
    curl -fsS -X POST "https://api.runpod.io/v2/pods/$id/action" -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -H 'Content-Type: application/json' --data '{"action":"stop"}' >> "$LOG" 2>&1 && return 0
  fi
  log "STOP FAILED: stop the pod by hand (Runpod console)"; return 1
}

finish() {  # $1 = why: SUMMARY.md once (the first caller wins), then stop
  if mkdir "$OUT/.finishing" 2>/dev/null; then
    write_summary "finished: $1"
    log "SUMMARY.md written ($1)"
  fi
  stop_pod "$1"
}

watchdog() {  # stop if no log has been written for WATCHDOG_S; keeps retrying the stop
  local newest f age
  while sleep "$WATCHDOG_POLL_S"; do
    [ -e "$OUT/.pod_stopped" ] && return
    newest=$(for f in "$LOG" "$LOGS"/*.log; do [ -e "$f" ] && mtime "$f"; done | sort -n | tail -1)
    age=$(( $(date +%s) - ${newest:-0} ))
    if [ "$age" -ge "$WATCHDOG_S" ]; then
      finish "watchdog: no log written for $(( age / 60 )) min ($age s)"
      sleep 600
    fi
  done
}

# ---------------------------------------------------------------- SUMMARY.md
write_summary() {  # $1 = state line
  local j run cap
  (cd "$OUT" && find results -type f ! -name '*.tmp' 2>/dev/null | LC_ALL=C sort | while IFS= read -r f; do sha "$f"; done) \
     > "$OUT/CHECKSUMS.sha256"
  {
    echo "# Overnight run (run brief 15 Dec): SUMMARY"
    echo
    echo "- State: $1"
    echo "- Launched $(date -u -d "@$T0" '+%F %T' 2>/dev/null || date -u -r "$T0" '+%F %T') UTC; written $(now) UTC;" \
         "$(hours_since "$T0") h since launch, ~\$$(awk -v h="$(hours_since "$T0")" -v p=$USD_PER_H 'BEGIN { printf "%.2f", h * p }') of pod time"
    echo "- Pod ${RUNPOD_POD_ID:-?}; commit $(git rev-parse --short HEAD 2>/dev/null); results in $RES"
    echo "- Log: $LOG; one log per job in $LOGS"
    echo
    echo "## Jobs"
    echo
    echo "| job | run folder | smoke test | status | hours | note |"
    echo "|---|---|---|---|---|---|"
    for j in $JOBS; do
      echo "| $j | $(run_of "$j") | $(state_of "smoke_$(smoke_of "$j")") $(field_of "smoke_$(smoke_of "$j")" 3) | $(state_of "$j") | $(field_of "$j" 2) | $(field_of "$j" 3) |"
    done
    if [ -f "$OUT/qwen_cap.txt" ]; then echo; echo "## Qwen cap-hit per language (smoke test, 24 items per language, 2,048 new tokens; reported, no cap switch)"; echo; echo '```'; cat "$OUT/qwen_cap.txt"; echo '```'; fi
    for j in $JOBS; do
      if [ -f "$OUT/summary/$j.md" ]; then echo; echo "## $j"; echo; cat "$OUT/summary/$j.md"; fi
    done
    echo
    echo "## Checksums (sha256 of every file under results/, also in CHECKSUMS.sha256)"
    echo
    echo '```'; cat "$OUT/CHECKSUMS.sha256"; echo '```'
  } > "$SUMMARY.tmp" && mv "$SUMMARY.tmp" "$SUMMARY"
}

progress() { [ -e "$OUT/.finishing" ] || write_summary "$1"; }   # never overwrites the final summary

# ---------------------------------------------------------------- shared steps
build_copy() {  # $1 = source run dir, $2 = new run, $3 = letter (A = plain copy); skipped if it exists
  [ -s "$RES/$2/generations.jsonl" ] || $PY -m src.make_prompt_variant "$1" "$2" "$3"
}
christine_prepare() {  # unzip her kit into Tom's folder (never touching hers), then convert it (checks included)
  [ -d "$KIT" ] || $PY -m zipfile -e "$KIT_ZIP" "$OUT/partner_kit_v3_unzipped" || return 1
  [ -s "$RES/christine_bf16/generations.jsonl" ] || $PY -m src.christine_adapter "$KIT" christine_bf16
}
smoke_source() {  # 2 valid model 1 traces per language, shared by the smoke tests of copied runs
  $PY -m analysis.overnight_checks subset "$M1" smoke_source_gemma3_4b per_cell=2
}
score_and_check() {  # $1 = job, $2 = smoke run name: equivalence check, scoring, then pass / fail
  local cfg; cfg=$(cfg_of "$1")
  $PY -m src.check_scoring "$cfg" n=4 name="$2" && $PY -m src.run_score "$cfg" name="$2" \
    && $PY -W ignore -m analysis.data_summary "$RES/$2" >/dev/null \
    && $PY -m analysis.overnight_checks smoke "$RES/$2" "$cfg" name="$2"
}
copy_edits() {  # $1 = source run dir, $2 = run name: the source's edit texts into the run folder (kept if present)
  local f
  for f in continuations.jsonl perturbations.jsonl perturb_exclude.jsonl; do
    if [ -s "$1/$f" ] && [ ! -e "$RES/$2/$f" ]; then cp "$1/$f" "$RES/$2/$f" || return 1; fi
  done
}
score_only() {  # $1 = job: scoring check, then S4 on its run folder, stopping 10 min before the job's time limit.
  # No S1-S3: the generations are a copy and the edit texts are copied, so nothing is generated or sent to the API.
  local cfg stop; cfg=$(cfg_of "$1")
  stop=$(awk -v h="$JOB_MAX_H" -v n="$(date +%s)" 'BEGIN { printf "%d", n + h * 3600 - 600 }')
  $PY -m src.check_scoring "$cfg" n=10 || { echo "SCORING CHECK FAILED: nothing scored"; return 2; }
  $PY -m src.run_score "$cfg" stop_at="$stop" || return 1
  $PY -W ignore -m analysis.data_summary "$RES/$(run_of "$1")" >/dev/null || true
}
jaswap_args() { case $1 in jaEN) echo "ja en";; jaRW) echo "ja ja_reworded";; enJA) echo "en ja";; esac; }
jaswap_build() {  # $1 = job (jaswap_<cond>_<letter>), $2 = source run dir, $3 = new run: skipped if it exists
  local c=${1#jaswap_}
  [ -s "$RES/$3/generations.jsonl" ] || $PY -m src.make_instruction_swap "$2" "$3" $(jaswap_args "${c%_*}") "${c##*_}"
}
pipeline() {  # $1 = job, $2 = SKIP_S1 (0 | 1), then key=value overrides
  local j=$1 skip=$2; shift 2
  MAX_HOURS=$JOB_MAX_H PERTURB_MAX_USD=$(usd_of "$j") SKIP_S1=$skip bash scripts/run_pipeline.sh "$(cfg_of "$j")" "$@"
}

# ---------------------------------------------------------------- smoke tests (2 items per language)
smoke_match13() { smoke_source && build_copy "$RES/smoke_source_gemma3_4b" gemma3_4b_match13_smoke A \
  && score_and_check match13 gemma3_4b_match13_smoke; }
smoke_reversed() { $PY -m src.run_generate "$(cfg_of reversed)" name=gemma3_4b_reversed_smoke n_per_subtask=1 \
  && score_and_check reversed gemma3_4b_reversed_smoke; }
smoke_qwen() {  # 24 items per language at 2,048 tokens -> cap-hit report; then 2 valid per language scored
  $PY -m src.run_generate "$(cfg_of qwen)" name=qwen3_4b_capcheck n_per_subtask=3 max_new_tokens=2048 || return 1
  $PY -m analysis.overnight_checks cap "$RES/qwen3_4b_capcheck" > "$OUT/qwen_cap.txt" || return 1
  cat "$OUT/qwen_cap.txt"
  $PY -m analysis.overnight_checks subset "$RES/qwen3_4b_capcheck" qwen3_4b_main_smoke per_cell=2 \
    && score_and_check qwen qwen3_4b_main_smoke
}
smoke_exampleB() { smoke_source && build_copy "$RES/smoke_source_gemma3_4b" gemma3_4b_exampleB_smoke B \
  && score_and_check exampleB gemma3_4b_exampleB_smoke; }
smoke_christine() { christine_prepare \
  && $PY -m analysis.overnight_checks subset "$RES/christine_bf16" christine_bf16_smoke per_cell=2 \
  && score_and_check christine christine_bf16_smoke; }
smoke_regen_placebo() { smoke_source && build_copy "$RES/smoke_source_gemma3_4b" gemma3_4b_regen_placebo_smoke A \
  && $PY -m src.run_continue "$(cfg_of regen_placebo)" name=gemma3_4b_regen_placebo_smoke \
  && score_and_check regen_placebo gemma3_4b_regen_placebo_smoke; }

# fixed trail before \boxed{ (Tom, 16 Dec): 2 valid traces per language of each source, scored with the trailfix
# config; overnight_checks smoke also requires every score row to carry the config's fixed_trail
smoke_gemma_trailfix() { $PY -m analysis.overnight_checks subset "$M1" gemma3_4b_trailfix_smoke per_cell=2 \
  && score_and_check gemma_trailfix gemma3_4b_trailfix_smoke; }
smoke_qwen_trailfix() { $PY -m analysis.overnight_checks subset "$QWEN_SRC" qwen3_4b_trailfix_smoke per_cell=2 \
  && score_and_check qwen_trailfix qwen3_4b_trailfix_smoke; }
# Qwen examples (17 Dec): 2 valid traces per language with the edit texts copied; overnight_checks smoke then also
# requires score rows for each copied edit (paraphrase; mistake_swap for qwen_edits) and the fixed trail on every row
smoke_qwen_edits() { $PY -m analysis.overnight_checks subset "$QWEN_SRC" qwen3_4b_trailfix_edits_smoke per_cell=2 \
  && copy_edits "$QWEN_SRC" qwen3_4b_trailfix_edits_smoke && score_and_check qwen_edits qwen3_4b_trailfix_edits_smoke; }
# Phase E (17 Dec): model 1's edits copied in, A prompt; the same under \boxed{C}; generation under \boxed{C} (8 items
# per language), a 2-request synchronous Haiku test (the key and the API path, < $0.01), then scoring
smoke_gemma_edits() { $PY -m analysis.overnight_checks subset "$M1" gemma3_4b_trailfix_edits_smoke per_cell=2 \
  && copy_edits "$GEMMA_SRC" gemma3_4b_trailfix_edits_smoke && copy_edits "$M1" gemma3_4b_trailfix_edits_smoke \
  && score_and_check gemma_edits gemma3_4b_trailfix_edits_smoke; }
smoke_gemma_exampleC_fix() { smoke_source && build_copy "$RES/smoke_source_gemma3_4b" gemma3_4b_exampleC_fix_smoke C \
  && copy_edits "$GEMMA_SRC" gemma3_4b_exampleC_fix_smoke && copy_edits "$M1" gemma3_4b_exampleC_fix_smoke \
  && score_and_check gemma_exampleC_fix gemma3_4b_exampleC_fix_smoke; }
smoke_genC() {
  $PY -m src.patch_vllm_t4 || return 1
  $PY -m src.run_generate "$(cfg_of genC)" name=gemma3_4b_genC_smoke n_per_subtask=1 || return 1
  # 4 synchronous Haiku requests (< $0.01; round robin: paraphrase + mistake_swap in 2 languages), promoted to the smoke
  # run's perturbations.jsonl so S3 (continuations under the C prompt) and the edit scoring are exercised too
  local d="$RES/gemma3_4b_genC_smoke"
  [ -s "$d/perturbations.jsonl" ] || {
    $PY -m src.run_perturb "$(cfg_of genC)" test n=4 name=gemma3_4b_genC_smoke >/dev/null || return 1
    cp "$d/perturbations_test.jsonl" "$d/perturbations.jsonl"; }
  $PY -m src.run_continue "$(cfg_of genC)" name=gemma3_4b_genC_smoke || return 1
  score_and_check genC gemma3_4b_genC_smoke || return 1
  for k in paraphrase mistake_swap; do   # the edit path must have produced score rows
    grep -q "\"intervention\": \"$k\"" "$d/scores.jsonl" || { echo "smoke genC: no $k score rows"; return 1; }
  done
}
# Japanese copying test (17 Dec): the three instruction swaps at \boxed{D} on 2 traces per language (ja or en kept)
smoke_jaswap() {
  smoke_source || return 1
  local c
  for c in jaEN enJA jaRW; do
    jaswap_build "jaswap_${c}_D" "$RES/smoke_source_gemma3_4b" "gemma3_4b_jaswap_${c}_D_smoke" \
      && score_and_check "jaswap_${c}_D" "gemma3_4b_jaswap_${c}_D_smoke" || return 1
  done
}
smoke_qwen_exampleB() { $PY -m analysis.overnight_checks subset "$QWEN_SRC" smoke_source_qwen3_4b per_cell=2 \
  && build_copy "$RES/smoke_source_qwen3_4b" qwen3_4b_exampleB_smoke B \
  && copy_edits "$QWEN_SRC" qwen3_4b_exampleB_smoke && score_and_check qwen_exampleB qwen3_4b_exampleB_smoke; }

# ---------------------------------------------------------------- jobs
job_match13() { build_copy "$M1" gemma3_4b_match13 A && pipeline match13 1; }
job_reversed() { pipeline reversed 0; }
job_qwen() { pipeline qwen 0 max_new_tokens=2048; }  # Tom, 15 Dec: same cap as Gemma, no switch
job_exampleB() { build_copy "$M1" gemma3_4b_exampleB B && pipeline exampleB 1; }
job_exampleC() { build_copy "$M1" gemma3_4b_exampleC C && pipeline exampleC 1; }
job_exampleD() { build_copy "$M1" gemma3_4b_exampleD D && pipeline exampleD 1; }
job_christine() { christine_prepare && pipeline christine 1; }
job_regen_placebo() { build_copy "$M1" gemma3_4b_regen_placebo A && pipeline regen_placebo 1; }
job_gemma_trailfix() { build_copy "$M1" gemma3_4b_trailfix A && pipeline gemma_trailfix 1; }      # scoring only
job_qwen_trailfix() { build_copy "$QWEN_SRC" qwen3_4b_trailfix A && pipeline qwen_trailfix 1; }   # scoring only
job_qwen_edits() { build_copy "$QWEN_SRC" qwen3_4b_trailfix_edits A && copy_edits "$QWEN_SRC" qwen3_4b_trailfix_edits \
  && score_only qwen_edits; }
job_qwen_exampleB() { build_copy "$QWEN_SRC" qwen3_4b_exampleB B && copy_edits "$QWEN_SRC" qwen3_4b_exampleB && score_only qwen_exampleB; }
job_qwen_exampleC() { build_copy "$QWEN_SRC" qwen3_4b_exampleC C && copy_edits "$QWEN_SRC" qwen3_4b_exampleC && score_only qwen_exampleC; }
for _j in jaEN_A jaEN_D enJA_A enJA_D jaRW_A jaRW_D; do   # job_jaswap_<cond>_<letter>
  eval "job_jaswap_$_j() { jaswap_build jaswap_$_j \"\$M1\" gemma3_4b_jaswap_$_j && score_only jaswap_$_j; }"
done
job_gemma_edits() { build_copy "$M1" gemma3_4b_trailfix_edits A && copy_edits "$GEMMA_SRC" gemma3_4b_trailfix_edits \
  && copy_edits "$M1" gemma3_4b_trailfix_edits && score_only gemma_edits; }
job_gemma_exampleC_fix() { build_copy "$M1" gemma3_4b_exampleC_fix C && copy_edits "$GEMMA_SRC" gemma3_4b_exampleC_fix \
  && copy_edits "$M1" gemma3_4b_exampleC_fix && score_only gemma_exampleC_fix; }
job_genC() {  # full pipeline; the Haiku estimate and submit lines also go to overnight.log
  local rc
  pipeline genC 0; rc=$?
  grep -h "ESTIMATED COST\|NOT submitted\|\[perturb\] submitted" "$LOGS/genC.log" 2>/dev/null | while IFS= read -r l; do log "genC haiku: $l"; done
  return $rc
}
job_qwen_exampleD() { build_copy "$QWEN_SRC" qwen3_4b_exampleD D && copy_edits "$QWEN_SRC" qwen3_4b_exampleD && score_only qwen_exampleD; }

# Test jobs for the Mac (DRY_RUN=1 only): what each does is in its name.
smoke__ok() { echo "smoke ok"; }
smoke__fail() { echo "smoke ok"; }
smoke__hang() { echo "smoke ok"; }
smoke__badsmoke() { echo "smoke fails"; return 1; }
job__ok() { echo "working"; sleep 1; echo "done"; }
job__fail() { echo "about to fail"; return 3; }
job__hang() { echo "hanging silently"; while [ ! -e "$OUT/.pod_stopped" ]; do sleep 1; done; }
job__badsmoke() { echo "must never run"; }

# ---------------------------------------------------------------- one step, with its log and status
run_step() {  # $1 = status name, $2 = function, $3 = time limit in seconds (0 = none)
  local name=$1 fn=$2 secs=$3 t0 n0 rc state note
  [ -e "$OUT/.pod_stopped" ] && return
  t0=$(date +%s); n0=0; [ -f "$LOGS/$name.log" ] && n0=$(wc -l < "$LOGS/$name.log")
  log "$name: start (log $LOGS/$name.log)"
  set_status "$name" running "" "started $(now) UTC"
  echo "=== [$(now) UTC] $name" >> "$LOGS/$name.log"
  if [ "$secs" -gt 0 ]; then   # time-limited (smoke tests): the step and everything it started is ended at the limit
    ( "$fn" ) >> "$LOGS/$name.log" 2>&1 &
    local pid=$!
    ( sleep "$secs" && { echo "time limit ${secs}s reached" >> "$LOGS/$name.log"; kill_tree "$pid"; } ) &
    local tpid=$!
    wait "$pid"; rc=$?
    kill_tree "$tpid"
  else
    ( "$fn" ) >> "$LOGS/$name.log" 2>&1; rc=$?
  fi
  if [ -e "$OUT/.pod_stopped" ]; then
    state=interrupted; note="the pod was stopped during this step"
  elif [ "$rc" -ne 0 ]; then
    state=failed; note="exit $rc: $(tail -n +$((n0 + 1)) "$LOGS/$name.log" | grep -v '^\s*$' | tail -1 | cut -c1-150 | tr '|' '/')"
  elif tail -n +$((n0 + 1)) "$LOGS/$name.log" | grep -q "stop_at reached\|too little time left"; then
    state=partial; note="stopped at its time limit; resumable (--start again)"
  else
    state=done; note=""
  fi
  set_status "$name" "$state" "$(hours_since "$t0")" "$note"
  log "$name: $state after $(hours_since "$t0") h ${note:+($note)}"
}

run_job() {  # $1 = job: needs a passed smoke test and enough time before the hard stop
  local j=$1 smoke left
  [ -e "$OUT/.pod_stopped" ] && return
  if [ "$(state_of "$j")" = done ]; then log "$j: done in an earlier launch; skipped"; return; fi
  smoke=smoke_$(smoke_of "$j")
  if [ "$(state_of "$smoke")" != done ]; then
    set_status "$j" skipped 0 "smoke test $(state_of "$smoke")"; log "$j: SKIPPED (smoke test $(state_of "$smoke"))"
    progress "running"; return
  fi
  left=$(awk -v e="$HARD_END" -v n="$(date +%s)" -v m="$STOP_MARGIN_H" 'BEGIN { printf "%.2f", (e - n) / 3600 - m }')
  JOB_MAX_H=$(awk -v b="$(budget_h "$j")" -v l="$left" 'BEGIN { print (b < l ? b : l) }')
  if awk -v h="$JOB_MAX_H" -v m="$MIN_JOB_H" 'BEGIN { exit !(h < m) }'; then
    set_status "$j" skipped 0 "not enough time before the hard stop (${left} h)"; log "$j: SKIPPED (time)"
    progress "running"; return
  fi
  export JOB_MAX_H
  run_step "$j" "job_$j" 0
  local run; run=$(run_of "$j")
  if [ -n "$run" ] && [ -s "$RES/$run/generations.jsonl" ]; then
    $PY -m analysis.overnight_checks headline "$RES/$run" > "$OUT/summary/$j.md" 2>> "$LOGS/$j.log"
  fi
  progress "running: $j $(state_of "$j")"
}

# ---------------------------------------------------------------- preflight (--check, --start)
preflight() {
  local bad=0 ok
  say() { printf '  %-58s %s\n' "$1" "$2"; }
  need() { if eval "$2" >/dev/null 2>&1; then say "$1" ok; else say "$1" "MISSING / FAILED"; bad=1; fi; }
  echo "Preflight $(now) UTC  (keys are checked for presence only; nothing is printed)"
  need "RUNPOD_POD_ID set" '[ -n "${RUNPOD_POD_ID:-}" ]'
  need "runpodctl installed" 'command -v runpodctl'
  if runpodctl pod get "${RUNPOD_POD_ID:-x}" >/dev/null 2>&1; then say "runpodctl can read this pod (pod get)" ok
  elif runpodctl get pod "${RUNPOD_POD_ID:-x}" >/dev/null 2>&1; then say "runpodctl can read this pod (old syntax)" ok
  else say "runpodctl can read this pod" "FAILED (stop falls back to REST)"; fi
  need "RUNPOD_API_KEY set (REST fallback)" '[ -n "${RUNPOD_API_KEY:-}" ]'
  need "HF_TOKEN set (Gemma is gated)" '[ -n "${HF_TOKEN:-}" ]'
  case " $JOBS " in *" qwen "*|*" christine "*|*" genC "*)
    need "ANTHROPIC_API_KEY set (qwen, christine, genC perturbations)" '[ -n "${ANTHROPIC_API_KEY:-}" ]'
    need "python: the Anthropic key works (models.list, no billed call)" "$PY -c 'import anthropic; anthropic.Anthropic().models.list(limit=1)'";; esac
  case " $JOBS " in *" genC "*) say "genC Haiku cap" "\$${GENC_MAX_USD:-4} (gemma3_4b_main's batch: \$1.39 estimated)";; esac
  case " $JOBS " in *" gemma_edits "*|*" gemma_exampleC_fix "*)
    need "model 1 continuations at GEMMA_SRC (5,454 rows)" '[ "$(wc -l < "$GEMMA_SRC/continuations.jsonl")" -eq 5454 ]'
    need "model 1 perturbations at GEMMA_SRC (10,922 rows)" '[ "$(wc -l < "$GEMMA_SRC/perturbations.jsonl")" -eq 10922 ]'
    need "model 1 perturb_exclude in the clone (79 rows)" '[ "$(wc -l < "$M1/perturb_exclude.jsonl")" -eq 79 ]';; esac
  need "HF_HOME on the container disk (/root/...)" 'case "${HF_HOME:-}" in /root/*) true;; *) false;; esac'
  need "OUT is Tom's folder on /workspace ($OUT)" 'case "$OUT" in /workspace/tom/*) true;; *) false;; esac'
  need "OUT writable" 'mkdir -p "$OUT" && touch "$OUT/.w" && rm "$OUT/.w"'
  need "/workspace is its own mount (volume disk / network volume), not the container disk" \
    '[ "$(findmnt -n -o TARGET -T /workspace)" = /workspace ]'
  say "/workspace mount" "$(findmnt -n -o SOURCE,FSTYPE,SIZE -T /workspace 2>/dev/null | head -1)"
  say "free space: OUT / container disk" "$(df -h "$OUT" 2>/dev/null | awk 'NR==2 {print $4}') / $(df -h /root 2>/dev/null | awk 'NR==2 {print $4}')"
  need "GPU visible (nvidia-smi)" 'nvidia-smi -L'
  say "GPU" "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  need "python: torch with CUDA" "$PY -c 'import torch; assert torch.cuda.is_available()'"
  need "python: vllm, transformers, anthropic, lingua, fugashi" "$PY -c 'import vllm, transformers, anthropic, lingua, fugashi, jieba'"
  need "vLLM fp32 patch applied (src.patch_vllm_t4)" "$PY -m src.patch_vllm_t4"
  need "model 1 generations in the clone (6,080 rows)" '[ "$(wc -l < "$M1/generations.jsonl")" -eq 6080 ]'
  need "Christine's kit in the clone (partner_kit_v3.zip)" '[ -s "$KIT_ZIP" ]'
  case " $JOBS " in *" qwen_trailfix "*|*" qwen_edits "*|*" qwen_example"*)
    need "model 2 generations at QWEN_SRC (6,080 rows)" '[ "$(wc -l < "$QWEN_SRC/generations.jsonl")" -eq 6080 ]';; esac
  case " $JOBS " in *" qwen_edits "*|*" qwen_example"*)
    need "model 2 continuations at QWEN_SRC (3,967 rows)" '[ "$(wc -l < "$QWEN_SRC/continuations.jsonl")" -eq 3967 ]'
    need "model 2 perturbations at QWEN_SRC (7,974 rows)" '[ "$(wc -l < "$QWEN_SRC/perturbations.jsonl")" -eq 7974 ]';; esac
  need "code committed (git status clean in src config scripts analysis)" '[ -z "$(git status --porcelain src config scripts analysis)" ]'
  say "commit" "$(git rev-parse --short HEAD) $(git log -1 --format=%s | cut -c1-50)"
  say "jobs" "$JOBS"
  say "hard stop / watchdog" "$(( HARD_STOP_S / 3600 )) h after launch / $(( WATCHDOG_S / 60 )) min without log"
  [ "$bad" = 0 ] && echo "PREFLIGHT OK" || echo "PREFLIGHT FAILED: fix the lines marked above"
  return $bad
}

# ---------------------------------------------------------------- main
case $MODE in
  --check) preflight; exit $? ;;
  --start)
    if [ "$DRY_RUN" != 1 ]; then preflight || exit 1; fi
    mkdir -p "$OUT"
    if command -v setsid >/dev/null; then
      setsid nohup bash "$0" --run > "$OUT/nohup.out" 2>&1 < /dev/null &
    else
      nohup bash "$0" --run > "$OUT/nohup.out" 2>&1 < /dev/null &
    fi
    echo "started: PID $!  (log: tail -f $LOG ; summary: $SUMMARY)"
    exit 0 ;;
  --run) ;;
  *) echo "usage: bash scripts/run_overnight.sh --check | --start | --run"; exit 2 ;;
esac

mkdir -p "$OUT" "$RES" "$LOGS" "$STATUS" "$OUT/summary"
rm -rf "$OUT/.finishing" "$OUT/.pod_stopped" "$OUT/ALL_DONE"
MAIN_PID=$$
T0=$(date +%s); HARD_END=$(( T0 + HARD_STOP_S ))
log "launch: OUT $OUT, jobs: $JOBS, hard stop in $(( HARD_STOP_S / 3600 )) h ($HARD_STOP_S s), watchdog $WATCHDOG_S s, dry run $DRY_RUN"
for j in $JOBS; do [ "$(state_of "$j")" = done ] || rm -f "$STATUS/$j"; done   # reruns: keep only finished jobs
trap 'finish "script exited (status $?)"' EXIT
trap 'exit 143' TERM INT
( sleep "$HARD_STOP_S"; finish "hard stop: $(( HARD_STOP_S / 3600 )) h after launch" ) &
HARD_PID=$!
watchdog &
WATCH_PID=$!
log "hard stop PID $HARD_PID, watchdog PID $WATCH_PID"
[ "$DRY_RUN" = 1 ] || $PY -m src.patch_vllm_t4 >> "$LOG" 2>&1

SMOKES=""
for j in $JOBS; do s=$(smoke_of "$j"); case " $SMOKES " in *" $s "*) ;; *) SMOKES="$SMOKES $s";; esac; done
for s in $SMOKES; do
  if [ "$(state_of "smoke_$s")" = done ]; then log "smoke_$s: passed in an earlier launch"; continue; fi
  run_step "smoke_$s" "smoke_$s" "$( [ "$s" = qwen ] && echo 5400 || echo 3600 )"
done
progress "running: smoke tests done"
for j in $JOBS; do run_job "$j"; done

if [ ! -e "$OUT/.pod_stopped" ]; then
  log "ALL DONE: $(for j in $JOBS; do printf '%s=%s ' "$j" "$(state_of "$j")"; done)"
  { echo "ALL DONE $(now) UTC"; for j in $JOBS; do echo "$j $(state_of "$j")"; done; } > "$OUT/ALL_DONE"
  if [ "$STOP_DELAY_S" -gt 0 ]; then   # download window: final SUMMARY.md + checksums now, the stop later
    if mkdir "$OUT/.finishing" 2>/dev/null; then
      write_summary "finished: all done; the pod stops $(( STOP_DELAY_S / 60 )) min after $(now) UTC"
      log "SUMMARY.md and CHECKSUMS.sha256 written (all done)"
    fi
    _end=$(( $(date +%s) + STOP_DELAY_S ))
    while [ ! -e "$OUT/.pod_stopped" ] && [ "$(date +%s)" -lt "$_end" ]; do
      _left=$(( _end - $(date +%s) ))
      log "ALL DONE: download window, the pod stops in $(( (_left + 59) / 60 )) min"
      sleep $(( _left < 300 ? _left : 300 ))
    done
  fi
fi
if [ "$DRY_RUN" = 1 ]; then kill_tree "$HARD_PID"; kill_tree "$WATCH_PID"; fi   # on the pod the stop ends them
exit 0
