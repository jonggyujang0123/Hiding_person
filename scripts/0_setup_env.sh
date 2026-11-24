#!/bin/bash
# Step 0. Python environment (tested: python 3.11, torch 2.11 + CUDA 12.8, RTX PRO 5000 Blackwell)
set -e
conda create -y -n hiding python=3.11
conda run -n hiding pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
conda run -n hiding pip install -r "$(dirname "$0")/../requirements.txt"
echo "done. activate with: conda activate hiding"
