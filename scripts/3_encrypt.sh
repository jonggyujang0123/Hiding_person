#!/bin/bash
# Step 3. AVIH defense: encrypt 2,000 gallery images for the service model (800 steps per batch, ~25 min).
set -e
source "$(dirname "$0")/config.sh"
$PY tools/encrypt.py --dataset $DATASET --method $METHOD --backbone $BACKBONE --batch_size 32 \
  > logs/3_encrypt.log 2>&1
echo "[step 3] done -> $BASE{,_img,_rec,_original}/"
