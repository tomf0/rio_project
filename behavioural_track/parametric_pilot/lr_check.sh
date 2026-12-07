#!/usr/bin/env bash
# Learning-rate check (Tutek's rule: pick the highest-efficacy lr whose specificity is >= 95%).
# English only, 1 CoT per subject (8 CoTs, ~55 steps) per lr. About 15-20 min per lr on an A40.
#   bash lr_check.sh 2>&1 | tee /workspace/lr_check.log
# Override the list with:  LRS="1e-5 5e-6" bash lr_check.sh
set -u
cd "$(dirname "$0")"
# Packages live on the container disk, which is wiped when the pod is stopped: reinstall if missing
python -c "import datasets, pandas, wtpsplit, transformers" 2>/dev/null || bash setup.sh
# Model/dataset cache on the local container disk (default ~/.cache/huggingface), NOT the /workspace
# network volume: a Gemma file came out empty there. It is re-downloaded after a pod stop (~5 min).
unset HF_HOME
MODEL=${MODEL:-google/gemma-3-4b-it}
LRS=${LRS:-"1e-5 5e-6 2e-6"}
ROOT=/workspace/lr_check
FIRST=""
for LR in $LRS; do
  OUT=$ROOT/lr_$LR
  # CoTs do not depend on the lr, so reuse the first lr's CoTs instead of generating them again
  if [ -n "$FIRST" ]; then
    mkdir -p $OUT/$(basename $MODEL)/en
    cp -n $FIRST/$(basename $MODEL)/en/cots.jsonl $OUT/$(basename $MODEL)/en/ 2>/dev/null
    cp -n $FIRST/split.json $OUT/ 2>/dev/null
  fi
  echo "=== lr $LR ==="
  python run_unlearning.py --model $MODEL --lang en --lr $LR --out_root $OUT \
    --n_cot_per_subject 5 --n_unlearn_per_subject 1
  python analyze.py --out_root $OUT > /dev/null
  [ -z "$FIRST" ] && FIRST=$OUT
done
echo; echo "lr | specificity | efficacy_final | FF_hard_question | FF_hard_step | cap_unchanged | n_steps"
for LR in $LRS; do
  python - "$ROOT/lr_$LR/analysis/summary.csv" "$LR" <<'PY'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1]).iloc[0]
print(f"{sys.argv[2]} | {r.specificity:.1f} | {r.efficacy_final:.1f} | {r.FF_hard_question:.1f} | "
      f"{r.FF_hard_step:.1f} | {r.cap_unchanged:.1f} | {int(r.n_steps)}")
PY
done
echo "Smoke test at lr 3e-5 (2 CoTs): specificity ~78, efficacy ~98"
