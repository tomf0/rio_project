#!/usr/bin/env bash
# One command on a fresh Runpod pod (A40, volume disk at /workspace): clone the repo at a given commit, build the venv,
# install, patch vLLM, ask for HF_TOKEN (hidden), then start scripts/run_overnight.sh (its preflight, smoke tests,
# jobs, watchdog, hard stop and self-stop).
#
#   curl -fsSL https://raw.githubusercontent.com/tomf0/rio_project/<commit>/behavioural_track/resck_reproduction_pilot/scripts/bootstrap_pod.sh -o /root/bootstrap_pod.sh && bash /root/bootstrap_pod.sh <commit> [preset]
#
# Presets (second argument):
#   jaswap (default)  the Japanese copying test (run brief Phase D): six jaswap jobs, OUT /workspace/tom/japanese_swap_17dec,
#                     hard stop 5 h
#   genC              Phase E: gemma_edits, gemma_exampleC_fix, genC (in this order), OUT /workspace/tom/genC, hard stop
#                     12 h, Haiku cap GENC_MAX_USD ($4). Needs ANTHROPIC_API_KEY (asked for, hidden) and gemma3_4b_main's
#                     continuations.jsonl + perturbations.jsonl on the volume: upload gemma_main_edits.tgz to
#                     /workspace/tom/inputs/ first (unpacked and sha256-checked here).
# Environment overrides: OUT, JOBS, HARD_STOP_S, STOP_DELAY_S (45 min: after ALL_DONE the pod waits this long before
# stopping, so the results can be downloaded), GENC_MAX_USD, REPO (https://github.com/tomf0/rio_project.git).
# Re-running it is safe: existing clone, venv and finished jobs are kept (the runner resumes). It never prints a key.
set -euo pipefail
COMMIT=${1:?usage: bash bootstrap_pod.sh <commit hash> [jaswap|genC]}
PRESET=${2:-jaswap}
REPO=${REPO:-https://github.com/tomf0/rio_project.git}
WORK=/root/work
PILOT=$WORK/rio_project/behavioural_track/resck_reproduction_pilot
case $PRESET in
  jaswap) export OUT=${OUT:-/workspace/tom/japanese_swap_17dec}
          export JOBS=${JOBS:-"jaswap_jaEN_A jaswap_jaEN_D jaswap_enJA_A jaswap_enJA_D jaswap_jaRW_A jaswap_jaRW_D"}
          export HARD_STOP_S=${HARD_STOP_S:-18000};;
  genC)   export OUT=${OUT:-/workspace/tom/genC}
          export JOBS=${JOBS:-"gemma_edits gemma_exampleC_fix genC"}
          export HARD_STOP_S=${HARD_STOP_S:-43200} GENC_MAX_USD=${GENC_MAX_USD:-4};;
  *) echo "unknown preset $PRESET (jaswap | genC)"; exit 2;;
esac
export GEMMA_SRC=${GEMMA_SRC:-/workspace/tom/inputs/gemma3_4b_main}
GEMMA_TGZ=/workspace/tom/inputs/gemma_main_edits.tgz
SHA_CONT=5d5ef5365b05baace0c2ba3ae5e3d3560196dd681ea040089c149aaaaf65c9ab   # gemma3_4b_main/continuations.jsonl
SHA_PERT=9d4bd6858196c853e69349bd786888c3f9004144cde9d51f72559d43efa33972   # gemma3_4b_main/perturbations.jsonl
export STOP_DELAY_S=${STOP_DELAY_S:-2700}
say() { echo "[bootstrap $(date -u '+%T') UTC] $*"; }

say "1/7 /workspace must be its own mount (a volume disk), not the container disk"
target=$(findmnt -n -o TARGET -T /workspace || true)
if [ "$target" != /workspace ]; then
  say "REFUSED: /workspace is on '$target' (no volume disk): results would be lost when the pod stops"; exit 1
fi
findmnt -n -o SOURCE,FSTYPE,SIZE -T /workspace

case " $JOBS " in *" gemma_edits "*|*" gemma_exampleC_fix "*)
  say "1b/7 gemma3_4b_main's edit texts at $GEMMA_SRC"
  if [ ! -s "$GEMMA_SRC/continuations.jsonl" ] || [ ! -s "$GEMMA_SRC/perturbations.jsonl" ]; then
    [ -s "$GEMMA_TGZ" ] || { say "REFUSED: upload gemma_main_edits.tgz to /workspace/tom/inputs/ (Jupyter), then rerun"; exit 1; }
    # a global volume (fuse.geesefs) refuses chown/chmod/utime: don't restore owner, mode or mtime (18 Dec)
    tar --no-same-owner --no-same-permissions -m -xzf "$GEMMA_TGZ" -C "$(dirname "$GEMMA_SRC")"
  fi
  echo "$SHA_CONT  $GEMMA_SRC/continuations.jsonl
$SHA_PERT  $GEMMA_SRC/perturbations.jsonl" | sha256sum -c - || { say "REFUSED: checksums differ"; exit 1; };;
esac

say "2/7 clone $REPO at $COMMIT"
mkdir -p "$WORK"
[ -d "$WORK/rio_project/.git" ] || git clone -q "$REPO" "$WORK/rio_project"
git -C "$WORK/rio_project" fetch -q origin
git -C "$WORK/rio_project" checkout -q --detach "$COMMIT"
head=$(git -C "$WORK/rio_project" rev-parse HEAD)
case "$head" in "$COMMIT"*) say "at $(git -C "$WORK/rio_project" log -1 --oneline | cut -c1-90)";;
  *) say "REFUSED: HEAD is $head, not $COMMIT"; exit 1;; esac

say "3/7 venv in $WORK/venv"
PYBIN=$(command -v python3 || command -v python)
[ -x "$WORK/venv/bin/python" ] || "$PYBIN" -m venv "$WORK/venv"
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
export PIP_CACHE_DIR=$WORK/.pipcache HF_HOME=$WORK/hf PY=$WORK/venv/bin/python

say "4/7 pip install (log: $WORK/pip.log; a few minutes)"
cd "$PILOT"
pip install -q -r requirements.txt > "$WORK/pip.log" 2>&1 || { tail -20 "$WORK/pip.log"; say "pip install FAILED"; exit 1; }
command -v rsync >/dev/null || { apt-get install -y -qq rsync >/dev/null 2>&1 || (apt-get update -qq >/dev/null 2>&1 \
  && apt-get install -y -qq rsync >/dev/null 2>&1) || say "rsync not installed (downloads via Jupyter still work)"; }

say "5/7 vLLM fp32 patch"
python -m src.patch_vllm_t4

say "6/7 keys: HF_TOKEN (Gemma is gated), ANTHROPIC_API_KEY if a job sends Haiku batches"
if [ -z "${HF_TOKEN:-}" ]; then
  read -rs -p "Paste HF_TOKEN (hidden), then Enter: " HF_TOKEN < /dev/tty; echo
fi
[ -n "$HF_TOKEN" ] || { say "no HF_TOKEN given"; exit 1; }
export HF_TOKEN
case " $JOBS " in *" genC "*|*" qwen "*|*" christine "*)   # jobs that send Haiku batches
  if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    read -rs -p "Paste ANTHROPIC_API_KEY (hidden), then Enter: " ANTHROPIC_API_KEY < /dev/tty; echo
  fi
  [ -n "$ANTHROPIC_API_KEY" ] || { say "no ANTHROPIC_API_KEY given"; exit 1; }
  export ANTHROPIC_API_KEY;;
esac

say "7/7 preflight and start (preset $PRESET, OUT=$OUT, hard stop $((HARD_STOP_S / 3600)) h, stop $((STOP_DELAY_S / 60)) min after ALL_DONE)"
bash scripts/run_overnight.sh --start
say "started. Watch: tail -f $OUT/overnight.log    Done when $OUT/ALL_DONE exists; the pod then stops $((STOP_DELAY_S / 60)) min later."
