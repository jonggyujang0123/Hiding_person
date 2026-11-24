#!/bin/bash
# Step 4. Reconstruction attack for every leakage in LEAKS (~7 min each).
# Attacks whose reconstructions already exist are skipped.
set -e
source "$(dirname "$0")/config.sh"
for n in $LEAKS; do
  D=${BASE}_attack_img_aug_${AUGMENT}_num_${n}_GAN_w_${W_GAN}
  [ $(find $D -name "*.jpg" 2>/dev/null | wc -l) -ge 2000 ] && continue
  $PY tools/attack.py --dataset $DATASET --method $METHOD --backbone $BACKBONE \
    --n_key_data $n --augment $AUGMENT --w_GAN $W_GAN > logs/4_attack_num_${n}.log 2>&1 &
  while [ $(jobs -rp | wc -l) -ge $JOBS ]; do wait -n; done
done
wait
echo "[step 4] done (leaks: $LEAKS)"
