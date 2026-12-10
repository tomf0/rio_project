#!/usr/bin/env bash
# Small test of the RERUN script (Resck CoT prompts, 1024 tokens, Redux-ok questions).
#   bash smoke_test.sh 2>&1 | tee /workspace/smoke_rerun.log
# STAGE=cots (default): only generate CoTs (5 per subject, all 8 subjects, en + ja + yo), no
#   unlearning, so you can read them and check their language. Roughly 15-25 min on an A40.
# STAGE=full: also unlearn 2 CoTs per language and print seconds per step.
set -u
cd "$(dirname "$0")"
python -c "import datasets, pandas, wtpsplit, transformers" 2>/dev/null || bash setup.sh
unset HF_HOME   # HF cache on the container disk, not the /workspace volume (see old README)
OUT=/workspace/smoke_rerun
STAGE=${STAGE:-cots}
EXTRA="--stop_after_cots"; [ "$STAGE" = "full" ] && EXTRA="--max_targets 2"
for LANG in ${LANGS:-en ja yo}; do
  python run_unlearning.py --lang $LANG --out_root $OUT --lr ${LR:-5e-6} \
    --n_cot_per_subject 5 --n_unlearn_per_subject 1 --n_verify_per_subject 5 $EXTRA
done
python analyze.py --out_root $OUT
echo "Read: $OUT/gemma-3-4b-it/<lang>/cots.jsonl  (field 'cot': which language? where does it end?)"
