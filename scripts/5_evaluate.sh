#!/bin/bash
# Step 5. Table I / II metrics on the 1,000 held-out pairs: original, protected, key model,
# random faces, and every attack. Existing results/*.json are skipped.
set -e
source "$(dirname "$0")/config.sh"
COMMON="--dataset $DATASET --method $METHOD --backbone $BACKBONE"
for mode in origin encrypted recon random; do
  [ -f ${R}_${mode}.json ] || $PY tools/evaluate.py $COMMON --eval $mode > logs/5_eval_$mode.log 2>&1
done
for n in $LEAKS; do
  [ -f ${R}_attack_num_${n}_aug_${AUGMENT}_GAN_${W_GAN}.json ] && continue
  $PY tools/evaluate.py $COMMON --eval attack --n_key_data $n --augment $AUGMENT --w_GAN $W_GAN \
    > logs/5_eval_attack_num_${n}.log 2>&1
done
grep -h "^\[" logs/5_eval_*.log
echo "[step 5] done -> results/*.json"
