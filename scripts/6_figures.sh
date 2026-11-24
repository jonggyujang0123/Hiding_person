#!/bin/bash
# Step 6. Qualitative figures.
set -e
source "$(dirname "$0")/config.sh"
$PY tools/make_figures.py --dataset $DATASET --method $METHOD --backbone $BACKBONE \
  --leaks "$LEAKS" --augment $AUGMENT --w_GAN $W_GAN
echo "[step 6] done -> results/figures/"
