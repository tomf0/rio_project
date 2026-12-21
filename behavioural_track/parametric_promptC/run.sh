#!/usr/bin/env bash
# Christine's unlearning run on Gemma-3-4B with \boxed{C} instead of \boxed{A} as the example in the CoT prompt.
# Called by ../../run_for_ej_christine.sh gemma. Needs HF_TOKEN (Gemma is gated). README.md in this folder has the details.
#
# Stage 0  Environment: must match Christine's main run (NVIDIA A40, torch 2.8.0+cu129, transformers 4.57.6,
#          pinned packages from the kit). Stops if it does not (ALLOW_ENV_DIFF=1 to go on; then stage 1 decides).
# Stage 1  Identity check (~10 min per language): regenerates CHECK_K of Christine's A-prompt CoTs per subject with the
#          UNCHANGED kit and requires byte-identical text. This shows that this machine reproduces her CoTs, so the
#          C CoTs below are the ones her (and Tom's bf16) pipeline would write. CHECK_K=0 skips it (not advised).
# Stage 2  Main run (= main run's code and settings; only the example letter changes): partner_kit_v3 code, its
#          run_all.sh defaults: the same question split, new base CoTs written under C, 19 matched questions per
#          subject, 3 steps per CoT, lr 5e-6, beta 0.1, mean NLL, 3 regenerated controls per step.
# Stage 3  Direct-answer controls (as the main run's second pass, run_direct_controls.sh): re-unlearns exactly the
#          recorded steps and reads the direct answer of the target and 3 controls per step (arms A Cp Bp Bt; en A Cp).
#          Code: direct_pass/ (the current kit; its --direct_only --steps_from_results path is the one used for the
#          main run's direct pass). DIRECT=0 skips it.
# Then analyze.py + analyze_direct_controls.py, and a tarball of the results (CoTs included) for Christine and Tom.
#
# Several GPUs in CUDA_VISIBLE_DEVICES: the languages are shared out between them. Re-running resumes.
# Several PODS: give them ONE shared network volume, the same OUT on it, each its own LANGS, and ALL_LANGS = every
# language of the whole run (README.md "Option 1"). Phase 2 waits for the base CoTs of every MATCH_LANGS language
# (matched questions = valid in all of them), so separate disks would wait 24 h and fail. The pod that finishes last
# runs the analysis and writes the tarball.
# Running fewer languages: set MATCH_LANGS too (the languages whose CoTs must all be valid for a matched question;
# default en es zh ja ar bn as in the main run). Leaving it at the default with fewer LANGS waits 24 h, then fails.
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=0   # Runpod images turn this on, but hf_transfer is not installed here
# Own Hugging Face cache on the container disk: Tom's Qwen job (same pod) downloads single files of the same datasets
# into the shared cache, after which `datasets` no longer finds MMLU-Redux's per-subject configs ("Available:
# ['default']"; seen in the 21 Dec test). run_all.sh unsets HF_HOME, so the cache is set with these two instead.
export HF_HUB_CACHE=${HF_HUB_CACHE_GEMMA:-$HOME/.cache/hf_gemma/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE_GEMMA:-$HOME/.cache/hf_gemma/datasets}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT_ZIP=$HERE/../partner_kit_v3.zip
OUT=${OUT:?set OUT}
LANGS=${LANGS:-"en es zh ja ar bn yo"}
export MATCH_LANGS=${MATCH_LANGS:-"en es zh ja ar bn"}
ALL_LANGS=${ALL_LANGS:-$LANGS}   # every language of the whole run (other pods' too)
TAG=${LANGS// /-}                # this pod's languages, for its own logs and markers
PYTHON=${PYTHON:-python3}
VENV=${VENV:-$OUT/venv}
CHECK_K=${CHECK_K:-2}
DIRECT=${DIRECT:-1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}   # the main run's build: torch 2.8.0+cu129
mkdir -p "$OUT"
: "${HF_TOKEN:?Gemma is gated: set HF_TOKEN}"
for l in $LANGS; do
  case " $MATCH_LANGS " in *" $l "*) ;; *) [ "$l" = yo ] || echo "NOTE: $l is not in MATCH_LANGS ($MATCH_LANGS)";; esac
done
for l in $MATCH_LANGS; do
  case " $ALL_LANGS " in *" $l "*) ;; *) echo "STOP: MATCH_LANGS has $l, which no pod runs (ALL_LANGS: $ALL_LANGS): the run would wait for its CoTs. Set MATCH_LANGS (or ALL_LANGS when several pods share OUT)."; exit 2;; esac
done
for l in $LANGS; do
  case " $ALL_LANGS " in *" $l "*) ;; *) echo "STOP: $l is in LANGS but not in ALL_LANGS"; exit 2;; esac
done

# kit preparation once per OUT; with several pods on one volume, the first one does it and the others wait
until mkdir "$OUT/.prep_lock" 2>/dev/null; do
  [ -e "$OUT/kit_ready_v2" ] && break
  if [ -n "$(find "$OUT/.prep_lock" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then rmdir "$OUT/.prep_lock" 2>/dev/null || true; fi   # stale lock
  echo "waiting for another pod to unpack the kit ..."; sleep 20
done
if [ ! -e "$OUT/kit_ready_v2" ]; then
  rm -rf "$OUT/kit" "$OUT/kit_A" "$OUT/direct_pass"; mkdir -p "$OUT/kit" "$OUT/kit_A" "$OUT/split"
  "$PYTHON" -m zipfile -e "$KIT_ZIP" "$OUT/kit"
  "$PYTHON" -m zipfile -e "$KIT_ZIP" "$OUT/kit_A"   # untouched copy (A prompt), for the identity check only
  cp "$OUT/kit/partner_kit_v3/reference/split_400.json" "$OUT/split/split.json"   # = the main run's split.json
  cp -r "$HERE/direct_pass" "$OUT/direct_pass"
  for l in en es zh ja ar bn yo; do   # every language, so that no A prompt is left in the C code
    for f in "$OUT/kit/partner_kit_v3/code/prompts/$l.yaml" "$OUT/direct_pass/prompts/$l.yaml"; do
      [ "$(grep -oF '\boxed{A}' "$f" | wc -l)" -eq 1 ] || { echo "$f: expected exactly one \\boxed{A}"; exit 1; }
      sed -i 's/\\boxed{A}/\\boxed{C}/' "$f"
      grep -qF '\boxed{C}' "$f" && ! grep -qF '\boxed{A}' "$f" || { echo "$f: the letter was not changed"; exit 1; }
    done
  done
  touch "$OUT/kit_ready_v2"
fi
rmdir "$OUT/.prep_lock" 2>/dev/null || true
CODE=$OUT/kit/partner_kit_v3/code
KIT_INFO=$OUT/kit/partner_kit_v3/KIT_INFO.json

[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV" \
  || { echo "python3 -m venv failed: install python3-venv (apt-get install -y python3-venv) or set VENV"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if [ ! -e "$VENV/pinned_ok" ]; then
  echo "installing torch 2.8.0 from $TORCH_INDEX and the kit's pinned packages (log: $OUT/pip.log)"
  { pip install -q torch==2.8.0 --index-url "$TORCH_INDEX" \
    && pip install -q -r "$OUT/kit/partner_kit_v3/env/requirements_pinned.txt"; } > "$OUT/pip.log" 2>&1 \
    || { tail -20 "$OUT/pip.log"; exit 1; }
  touch "$VENV/pinned_ok"
fi

echo "=== Stage 0: environment vs Christine's main run $(date) ==="
python - "$KIT_INFO" <<'PY'
import json, os, sys, torch, transformers
info = json.load(open(sys.argv[1])); ref = info["cot_run_env"]
if not torch.cuda.is_available():
    sys.exit("STOP: no CUDA GPU visible to torch")
now = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "transformers": transformers.__version__, "cuda": torch.version.cuda}
print("main run:", ref); print("this pod:", now)
diff = [k for k in ("gpu", "torch", "transformers", "cuda") if ref.get(k) != now[k]]
if diff and os.environ.get("ALLOW_ENV_DIFF") != "1":
    sys.exit(f"STOP: {diff} differ from the main run. Use an NVIDIA A40 and the versions above (README.md), "
             "or set ALLOW_ENV_DIFF=1 to try anyway (the identity check then decides).")
from huggingface_hub import model_info
pin = info["hf_revisions"]["google/gemma-3-4b-it"]["pin"]
try:
    sha = model_info("google/gemma-3-4b-it").sha
except Exception as e:
    sys.exit(f"STOP: cannot read google/gemma-3-4b-it on Hugging Face ({e}); check HF_TOKEN and the licence")
if sha != pin and os.environ.get("ALLOW_ENV_DIFF") != "1":
    sys.exit(f"STOP: google/gemma-3-4b-it is now at {sha}, the main run used {pin}")
print("model revision:", sha, "(= main run)" if sha == pin else "(DIFFERS from the main run)")
PY

IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
read -ra langs <<< "$LANGS"
n=${#gpus[@]}; [ "$n" -le "${#langs[@]}" ] || n=${#langs[@]}
share_of() { local s="" i; for ((i = $1; i < ${#langs[@]}; i += n)); do s="$s ${langs[$i]}"; done; echo "${s# }"; }

if [ "$CHECK_K" != "0" ] && [ ! -e "$OUT/identity_ok_$TAG" ]; then
  echo "=== Stage 1: identity check, $CHECK_K CoTs per subject per language under the A prompt $(date) ==="
  KA=$OUT/kit_A/partner_kit_v3/code; CHK=$OUT/_identity_check_$TAG; ILOG=$OUT/identity_check_$TAG
  (cd "$KA" && python make_partner_split.py --out_root "$CHK" --n_cot_per_subject 50 --langs $LANGS \
      --check_prompts --model google/gemma-3-4b-it) > "$ILOG.log" 2>&1 \
    || { tail -20 "$ILOG.log"; echo "STOP: split or prompt check failed (datasets changed?)"; exit 1; }
  pids=()
  for ((g = 0; g < n; g++)); do
    (for L in $(share_of $g); do
       CUDA_VISIBLE_DEVICES=${gpus[$g]} python "$KA/run_unlearning_v3.py" --lang "$L" --model google/gemma-3-4b-it \
         --out_root "$CHK" --fixed_shape_cots --stop_after_cots --n_base_cots_per_subject "$CHECK_K" || exit 1
     done) >> "${ILOG}_gpu$g.log" 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { tail -20 "$ILOG"_gpu*.log; echo "STOP: identity-check generation failed"; exit 1; }
  (cd "$KA" && python compare_cots.py "$CHK" --langs $LANGS --min_shared $((CHECK_K * 8))) | tee -a "$ILOG.log" \
    || { echo "STOP: this machine does not reproduce Christine's CoTs. Do not continue; send $ILOG*.log and $CHK/gemma-3-4b-it/*/cots.jsonl to Christine."; exit 1; }
  touch "$OUT/identity_ok_$TAG"
fi

echo "=== Stage 2: unlearning under the C prompt $(date) ==="
pids=()
for ((g = 0; g < n; g++)); do
  share=$(share_of $g)
  echo "GPU ${gpus[$g]}: $share (log: $OUT/gpu${g}_$TAG.log)"
  CUDA_VISIBLE_DEVICES=${gpus[$g]} LANGS="$share" SRC="$OUT/split" OUT="$OUT/results" ANALYZE=0 AUTO_STOP=0 \
    MAX_HOURS=${MAX_HOURS:-96} WAIT_HOURS=24 bash "$CODE/run_all.sh" > "$OUT/gpu${g}_$TAG.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
# run_all.sh carries on after a failed language, so look in its log too
if grep -hE 'failed \(exit|stopping\.$' "$OUT"/gpu*_"$TAG".log; then rc=1; fi
[ $rc -eq 0 ] || { echo "a language failed: see $OUT/gpu*_$TAG.log. Run the same line again to resume"; exit 1; }
for l in $LANGS; do   # run_all.sh can finish without an error and without results
  f=$OUT/results/gemma-3-4b-it/$l/results.jsonl
  [ -s "$f" ] || { echo "$l: no unlearned steps in $f"; exit 1; }
  echo "$l: $(wc -l < "$f") unlearned steps"
done
mkdir -p "$OUT/results/analysis"   # the analysis runs once at the end, over every language

if [ "$DIRECT" = "1" ]; then
  echo "=== Stage 3: direct-answer controls (3 per step, arms A Cp Bp Bt) $(date) ==="
  pids=()
  for ((g = 0; g < n; g++)); do
    CUDA_VISIBLE_DEVICES=${gpus[$g]} LANGS="$(share_of $g)" OUT="$OUT/results" DCTL_N=3 DIRECT_ARMS="A Cp Bp Bt" \
      AUTO_STOP=0 MAX_HOURS=${MAX_HOURS:-96} bash "$OUT/direct_pass/run_direct_controls.sh" > "$OUT/direct_gpu${g}_$TAG.log" 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  if grep -hE 'failed \(exit|Deadline reached' "$OUT"/direct_gpu*_"$TAG".log; then rc=1; fi
  [ $rc -eq 0 ] || { echo "the direct pass failed: see $OUT/direct_gpu*_$TAG.log. Run the same line again to resume"; exit 1; }
  for l in $LANGS; do   # it can end without an error and without results
    f=$OUT/results/gemma-3-4b-it/$l/results_directctl.jsonl
    [ -s "$f" ] || { echo "$l: the direct pass wrote nothing ($f): see $OUT/direct_gpu*_$TAG.log"; exit 1; }
    echo "$l: $(wc -l < "$f") direct-pass steps"
  done
fi
for l in $LANGS; do touch "$OUT/lang_done_$l"; done

# Final analysis over ALL languages, once: by the pod that finishes last (mkdir is the lock)
missing=""; for l in $ALL_LANGS; do [ -e "$OUT/lang_done_$l" ] || missing="$missing $l"; done
if [ -n "$missing" ]; then
  echo "This pod's languages ($LANGS) are done. Still running on other pods:$missing. The last pod to finish writes the tarball."
  exit 0
fi
if ! mkdir "$OUT/.final_lock" 2>/dev/null; then echo "Another pod is writing the final analysis."; exit 0; fi
echo "=== Final analysis over $ALL_LANGS $(date) ==="
(cd "$CODE" && python analyze.py --out_root "$OUT/results") > "$OUT/analysis_log.txt" 2>&1 \
  || echo "analyze.py failed (the raw results are fine): $OUT/analysis_log.txt"
if [ "$DIRECT" = "1" ]; then
  (cd "$OUT/direct_pass" && python analyze_direct_controls.py --out_root "$OUT/results") \
    > "$OUT/results/analysis/direct_controls_log.txt" 2>&1 \
    || echo "analyze_direct_controls.py failed (the raw results are fine): $OUT/results/analysis/direct_controls_log.txt"
fi
cp "$OUT"/identity_check*.log "$OUT/results/" 2>/dev/null || true
tar -czf "$OUT/../gemma_promptC.tar.gz" -C "$OUT" results
rmdir "$OUT/.final_lock"
echo "Done: $OUT/../gemma_promptC.tar.gz (unlearning results, direct controls, analysis, and the C CoTs in results/gemma-3-4b-it/<lang>/cots.jsonl)"
