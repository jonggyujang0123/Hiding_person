#!/bin/bash
# Steps 1-6 end to end (run scripts/0_setup_env.sh once beforehand and activate the env).
# Steps whose outputs already exist are skipped; delete the output to rerun.
set -e
D="$(dirname "$0")"
source "$D/config.sh"
bash "$D/1_download.sh"
[ -f checkpoint/key_model_${DATASET}_G.pth ] || bash "$D/2_train_keymodel.sh"
[ $(find $BASE -name "*.pt" 2>/dev/null | wc -l) -ge 2000 ] || bash "$D/3_encrypt.sh"
bash "$D/4_attack.sh"
bash "$D/5_evaluate.sh"
bash "$D/6_figures.sh"
