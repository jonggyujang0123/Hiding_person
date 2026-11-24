# Shared settings for every step. Override on the command line, e.g.
#   LEAKS=100 GPU=1 bash scripts/4_attack.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY="${PY:-python}"

DATASET=agedb_30
METHOD="${METHOD:-AdaFace}"          # service (cloud) FR model
BACKBONE="${BACKBONE:-ir_18_casia}"
LEAKS="${LEAKS:-10 30 100 700}"      # leaked images out of the 1,000 attacker-side images (1/3/10/70%)
AUGMENT="${AUGMENT:-True}"           # augmented identity loss
W_GAN="${W_GAN:-1.0}"                # GAN prior (0.0 disables)
JOBS="${JOBS:-3}"                    # attacks run in parallel on the GPU
BASE="data/face/$DATASET/${METHOD}_${BACKBONE}"
R="results/${DATASET}_${METHOD}_${BACKBONE}"
mkdir -p logs
