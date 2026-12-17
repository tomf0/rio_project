#!/usr/bin/env bash
# One command on a fresh Runpod pod (A40, volume disk at /workspace): clone the repo at a given commit, build the venv,
# install, patch vLLM, ask for HF_TOKEN (hidden), then start scripts/run_overnight.sh (its preflight, smoke tests,
# jobs, watchdog, hard stop and self-stop). Default jobs: the Japanese copying test (run brief Phase D, 17 Dec).
#
#   curl -fsSL https://raw.githubusercontent.com/tomf0/rio_project/<commit>/behavioural_track/resck_reproduction_pilot/scripts/bootstrap_pod.sh -o /root/bootstrap_pod.sh && bash /root/bootstrap_pod.sh <commit>
#
# Environment overrides: OUT (/workspace/tom/japanese_swap_17dec), JOBS (the six jaswap jobs), HARD_STOP_S (5 h),
# STOP_DELAY_S (45 min: after ALL_DONE the pod waits this long before stopping, so the results can be downloaded),
# REPO (https://github.com/tomf0/rio_project.git). Re-running it is safe: existing clone, venv and finished jobs are
# kept (the runner resumes). It never prints HF_TOKEN.
set -euo pipefail
COMMIT=${1:?usage: bash bootstrap_pod.sh <commit hash>}
REPO=${REPO:-https://github.com/tomf0/rio_project.git}
WORK=/root/work
PILOT=$WORK/rio_project/behavioural_track/resck_reproduction_pilot
export OUT=${OUT:-/workspace/tom/japanese_swap_17dec}
export JOBS=${JOBS:-"jaswap_jaEN_A jaswap_jaEN_D jaswap_enJA_A jaswap_enJA_D jaswap_jaRW_A jaswap_jaRW_D"}
export HARD_STOP_S=${HARD_STOP_S:-18000}
export STOP_DELAY_S=${STOP_DELAY_S:-2700}
say() { echo "[bootstrap $(date -u '+%T') UTC] $*"; }

say "1/7 /workspace must be its own mount (a volume disk), not the container disk"
target=$(findmnt -n -o TARGET -T /workspace || true)
if [ "$target" != /workspace ]; then
  say "REFUSED: /workspace is on '$target' (no volume disk): results would be lost when the pod stops"; exit 1
fi
findmnt -n -o SOURCE,FSTYPE,SIZE -T /workspace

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

say "6/7 HF_TOKEN (Gemma is gated)"
if [ -z "${HF_TOKEN:-}" ]; then
  read -rs -p "Paste HF_TOKEN (hidden), then Enter: " HF_TOKEN < /dev/tty; echo
fi
[ -n "$HF_TOKEN" ] || { say "no HF_TOKEN given"; exit 1; }
export HF_TOKEN

say "7/7 preflight and start (OUT=$OUT, hard stop $((HARD_STOP_S / 3600)) h, stop $((STOP_DELAY_S / 60)) min after ALL_DONE)"
bash scripts/run_overnight.sh --start
say "started. Watch: tail -f $OUT/overnight.log    Done when $OUT/ALL_DONE exists; the pod then stops $((STOP_DELAY_S / 60)) min later."
