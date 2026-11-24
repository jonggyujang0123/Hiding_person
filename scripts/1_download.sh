#!/bin/bash
# Step 1. Download AgeDB-30, CelebA (auxiliary data) and the face recognition checkpoints.
set -e
source "$(dirname "$0")/config.sh"
mkdir -p data/downloads data/celeba checkpoint

# AgeDB-30 verification set (InsightFace .bin), mirror on Hugging Face
BIN=data/downloads/agedb_30.bin
SHA=1af672c0ea829b95951b12628687956fe54263614b60b0ec5af9cdfdc4480b30
if [ ! -f "$BIN" ]; then
  curl -L --fail -o "$BIN" https://huggingface.co/datasets/Icar/val_sets/resolve/main/agedb_30.bin
fi
echo "$SHA  $BIN" | sha256sum -c -
if [ ! -f data/faces_emore/agedb_30/memfile/mem_file.dat ]; then
  $PY tools/prepare_agedb.py "$BIN" data/faces_emore
fi

# Face recognition models (AdaFace official Google Drive links)
#   service model : AdaFace IR-18 (CASIA-WebFace)  -> attacked / used by AVIH
#   evaluation    : AdaFace IR-101 (MS1MV2)        -> independent identity check
[ -f checkpoint/adaface_ir18_casia.ckpt ]   || gdown 1BURBDplf2bXpmwOL1WVzqtaVmQl9NpPe -O checkpoint/adaface_ir18_casia.ckpt
[ -f checkpoint/adaface_ir101_ms1mv2.ckpt ] || gdown 1m757p4-tUU5xlSHLaO04sqnhvqankimN -O checkpoint/adaface_ir101_ms1mv2.ckpt

# CelebA (attacker's auxiliary face prior; read by torchvision.datasets.CelebA)
if [ ! -d data/celeba/img_align_celeba ]; then
  gdown 1I7JByq5cA3jeiEgxwtXAOOi8jwupQvCX -O data/celeba/celeba.zip
  unzip -q -o data/celeba/celeba.zip -d data/celeba -x "__MACOSX/*"
  unzip -q -o data/celeba/img_align_celeba.zip -d data/celeba -x "__MACOSX/*"
  rm -f data/celeba/celeba.zip data/celeba/img_align_celeba.zip
fi
$PY -c "import torchvision; print('CelebA train:', len(torchvision.datasets.CelebA(root='./data', split='train')))"
echo "[step 1] done"
