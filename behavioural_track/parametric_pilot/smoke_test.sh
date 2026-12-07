#!/usr/bin/env bash
# Small test before the real run (~10-15 min incl. model download, roughly $0.10-0.15).
# Checks: datasets load and line up, the model loads, FF2 layers are found, CoTs look sane,
# SaT splits them, and it prints SECONDS PER STEP, which sets how many questions fit in $15.
set -u
cd "$(dirname "$0")"
# Packages live on the container disk, which is wiped when the pod is stopped: reinstall if missing
python -c "import datasets, pandas, wtpsplit, transformers" 2>/dev/null || bash setup.sh
# Model/dataset cache on the local container disk (default ~/.cache/huggingface), NOT the /workspace
# network volume: a Gemma file came out empty there. It is re-downloaded after a pod stop (~5 min).
unset HF_HOME
OUT=/workspace/smoke
SUBJ="high_school_mathematics clinical_knowledge"   # one reasoning, one knowledge subject
for MODEL in google/gemma-3-4b-it; do
  for LANG in en ja; do
    python run_unlearning.py --model $MODEL --lang $LANG --out_root $OUT \
      --subjects $SUBJ --n_cot_per_subject 10 --n_unlearn_per_subject 1 --max_targets 2
  done
done
python analyze.py --out_root $OUT
echo "Look at: $OUT/*/*/cots.jsonl (are the CoTs sensible? how many steps?) and the seconds per step above."
