#!/bin/bash
# Step 2. Train the defender's key model (U-Net) on AgeDB-30.  (~5 min)
set -e
source "$(dirname "$0")/config.sh"
$PY tools/train_keymodel.py --dataset $DATASET --epochs 30 > logs/2_train_keymodel.log 2>&1
grep -o "Epoch \[.*" logs/2_train_keymodel.log | tail -2
echo "[step 2] done -> checkpoint/key_model_${DATASET}_G.pth"
