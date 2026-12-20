#!/usr/bin/env bash
# Christine's unlearning run on Gemma-3-4B with \boxed{C} instead of \boxed{A} as the example in the CoT prompt.
# Called by ../../run_for_ej.sh gemma. Needs HF_TOKEN (Gemma is gated).
#
# The code is partner_kit_v3.zip exactly as Christine packed it; only the example letter in prompts/<lang>.yaml changes.
# Then her run_all.sh with its defaults: the same question split, new base CoTs written under C, 19 matched questions per
# subject, 3 steps per CoT, lr 5e-6, beta 0.1, 3 controls.
#
# FOR CHRISTINE TO CHECK:
#   1. Is partner_kit_v3.zip (14 Dec) still the code and settings of your main run?
#   2. The matched questions are picked again from the new CoTs, so a few can differ from your A run. Compare the two
#      runs on the questions they share.
#   3. LANGS: drop yo to save time?
#
# Several GPUs in CUDA_VISIBLE_DEVICES: the languages are shared out between them. Re-running resumes.
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=0   # Runpod images turn this on, but hf_transfer is not installed here
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT_ZIP=$HERE/../partner_kit_v3.zip
OUT=${OUT:?set OUT}
LANGS=${LANGS:-"en es zh ja ar bn yo"}
PYTHON=${PYTHON:-python3}
VENV=${VENV:-$OUT/venv}
mkdir -p "$OUT"
: "${HF_TOKEN:?Gemma is gated: set HF_TOKEN}"

if [ ! -e "$OUT/kit_ready" ]; then
  rm -rf "$OUT/kit"; mkdir -p "$OUT/kit" "$OUT/split"
  "$PYTHON" -m zipfile -e "$KIT_ZIP" "$OUT/kit"
  cp "$OUT/kit/partner_kit_v3/reference/split_400.json" "$OUT/split/split.json"
  for l in $LANGS; do
    f=$OUT/kit/partner_kit_v3/code/prompts/$l.yaml
    [ "$(grep -oF '\boxed{A}' "$f" | wc -l)" -eq 1 ] || { echo "$f: expected exactly one \\boxed{A}"; exit 1; }
    sed -i 's/\\boxed{A}/\\boxed{C}/' "$f"
    grep -qF '\boxed{C}' "$f" || { echo "$f: the letter was not changed"; exit 1; }
  done
  touch "$OUT/kit_ready"
fi
CODE=$OUT/kit/partner_kit_v3/code

[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
echo "installing (log: $OUT/pip.log)"
pip install -q torch==2.8.0 transformers==4.57.6 wtpsplit==2.2.3 -r "$CODE/requirements.txt" > "$OUT/pip.log" 2>&1 \
  || { tail -20 "$OUT/pip.log"; exit 1; }

IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
read -ra langs <<< "$LANGS"
n=${#gpus[@]}; [ "$n" -le "${#langs[@]}" ] || n=${#langs[@]}
pids=()
for ((g = 0; g < n; g++)); do
  share=""
  for ((i = g; i < ${#langs[@]}; i += n)); do share="$share ${langs[$i]}"; done
  echo "GPU ${gpus[$g]}:$share (log: $OUT/gpu$g.log)"
  CUDA_VISIBLE_DEVICES=${gpus[$g]} LANGS="${share# }" SRC="$OUT/split" OUT="$OUT/results" ANALYZE=0 AUTO_STOP=0 \
    MAX_HOURS=${MAX_HOURS:-96} WAIT_HOURS=24 bash "$CODE/run_all.sh" > "$OUT/gpu$g.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
# run_all.sh carries on after a failed language, so look in its log too
if grep -hE 'failed \(exit|stopping\.$' "$OUT"/gpu*.log; then rc=1; fi
[ $rc -eq 0 ] || { echo "a language failed: see $OUT/gpu*.log. Run the same line again to resume"; exit 1; }
for l in $LANGS; do   # run_all.sh can finish without an error and without results
  f=$OUT/results/gemma-3-4b-it/$l/results.jsonl
  [ -s "$f" ] || { echo "$l: no unlearned steps in $f"; exit 1; }
  echo "$l: $(wc -l < "$f") unlearned steps"
done
cd "$CODE" && python analyze.py --out_root "$OUT/results" > "$OUT/analysis_log.txt" 2>&1 \
  || echo "analyze.py failed (the raw results are fine): $OUT/analysis_log.txt"
tar -czf "$OUT/../gemma_promptC.tar.gz" -C "$OUT" results
