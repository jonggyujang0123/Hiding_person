# Reconstruction Attack against AVIH — AgeDB-30

Code for *"Unveiling Hidden Visual Information: A Reconstruction Attack Against Adversarial Visual
Information Hiding"*, IEEE Transactions on Neural Networks and Learning Systems, 2025
([IEEE Xplore](https://ieeexplore.ieee.org/document/10979288), [arXiv:2408.04261](https://arxiv.org/abs/2408.04261)),
reduced to the AgeDB-30 part of Table I and Table II: **AdaFace IR-18 (CASIA) service model, 1 / 3 / 10 / 70% leakage**.

- **Defense (AVIH):** gallery face images are encrypted into noise-like images that the cloud FR model
  still recognises, and that only the owner's *key model* (U-Net) can restore.
- **Attack:** an honest-but-curious server (white-box access to the FR model) sees a few encrypted images
  that share one key model (*leakage*). It trains its own key model with an **augmented identity loss**
  and a **GAN prior** (CelebA as the auxiliary data), then restores *every* encrypted image.

Data split: the first 2,000 AgeDB-30 gallery images are encrypted. Images 0–999 belong to the attacker side
(the first *n* of them are the leaked ones: 10 / 30 / 100 / 700). Images 1000–1999 are held out for evaluation.

## Run

```bash
bash scripts/0_setup_env.sh          # once: conda env "hiding" (python 3.11, torch cu128)
conda activate hiding

bash scripts/1_download.sh           # AgeDB-30 (.bin -> memfile), CelebA, AdaFace IR-18 / IR-101 (no login needed)
bash scripts/2_train_keymodel.sh     # defender's key model (U-Net), ~5 min
bash scripts/3_encrypt.sh            # AVIH encryption of 2,000 gallery images, ~25 min
bash scripts/4_attack.sh             # attack at 1 / 3 / 10 / 70% leakage, ~7 min each (3 in parallel)
bash scripts/5_evaluate.sh           # Table I / II metrics -> results/*.json
bash scripts/6_figures.sh            # results/figures/*.png

# or everything at once (finished steps are skipped)
bash scripts/run_all.sh
```

Settings live in `scripts/config.sh` and can be overridden on the command line:

```bash
LEAKS=100 AUGMENT=False W_GAN=0.0 bash scripts/4_attack.sh            # ablation: no aug, no GAN (Table IV)
GPU=1 JOBS=2 bash scripts/run_all.sh
```

## Outputs

| path | content |
|---|---|
| `results/*.json` | metrics per condition: origin, encrypted, recon, random, `attack_num_{n}_...` |
| `results/figures/qualitative.png` | original / protected / key model / attack (10%) for held-out faces |
| `results/figures/leakage_qualitative.png` | held-out faces reconstructed at 1 / 3 / 10 / 70% leakage (cf. Fig. 7) |
| `data/face/agedb_30/AdaFace_ir_18_casia/*.pt` | encrypted images (what the server sees) |
| `data/face/agedb_30/AdaFace_ir_18_casia_{original,img,rec}/` | original / encrypted / key-model restoration (jpg) |
| `data/face/agedb_30/AdaFace_ir_18_casia_attack_img_aug_True_num_{n}_GAN_w_1.0/` | attack reconstructions |
| `logs/` | logs of every step |

## Metrics

- **Identity (Table I):** pair *i* = (original query image *i*, evaluated gallery image *i*), 1,000 pairs
  (half genuine). Verification uses an independent **AdaFace IR-101 (MS1MV2)** model.
  - `verif_acc`: 10-fold verification accuracy (`face/evaluate_utils.py`).
  - `tar_far_0.01`: TAR at FAR = 0.01.
  - **Note:** the "TPR" values reported in Table I of the paper are this 10-fold verification accuracy
    (`verif_acc`), not the TAR at a fixed FAR. The original evaluation script printed the accuracy under the
    label "TAR@FAR=0.01". Both values are now reported separately.
  - **Random:** 1,000 random CelebA test faces used as the gallery.
- **Image quality (Table II)** vs. the original gallery image, per image and then averaged: MSE, LPIPS (AlexNet),
  PSNR, CLIP ViT-B/32 cosine, SSIM. The images are in [-1, 1].

## Results (Table I, one run)

AgeDB-30, AdaFace IR-18 service model, 1,000 held-out pairs. TPR = 10-fold verification accuracy with
AdaFace IR-101.

| | leaked data | TPR |
|---|---|---|
| Ours | 1% | 0.653 |
| Ours | 3% | 0.693 |
| Ours | 10% | 0.874 |
| Ours | 70% | 0.947 |
| Original | - | 0.980 |
| Protected | - | 0.213 |
| Key model | - | 0.979 |
| Random | - | 0.009 |

Note: the results change from run to run with the randomness of the key-model training and the encryption
(AVIH), not only of the attack. Because building the key model and the encrypted data takes a long time, the
paper trains one key model and encrypts the data once, and runs the attack with different seeds on them.

## Layout

```
scripts/      step scripts + config.sh
tools/        prepare_agedb.py, train_keymodel.py, encrypt.py, attack.py, evaluate.py, make_figures.py, paths.py
model/        U-Net key model + PatchGAN discriminator
face/         AdaFace / ArcFace wrappers, verification metrics
dataloader/   AgeDB-30 memfile loader, image-folder dataset
```

## Third-party code

Parts of this repository are adapted from the following projects, under their licenses:

| files | source | license |
|---|---|---|
| `face/networks/AdaFace.py` (IR backbones) | [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) | MIT |
| `face/networks/ArcFace.py`, `face/networks/FaceModel.py` | [ShawnXYang/Face-Robustness-Benchmark](https://github.com/ShawnXYang/Face-Robustness-Benchmark) (RobFR) | Apache-2.0 |
| `model/keymodel.py` (U-Net, PatchGAN discriminator) | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN) | MIT |
| `face/evaluate_utils.py` (verification metrics) | [davidsandberg/facenet](https://github.com/davidsandberg/facenet) | MIT |

The files were modified for this project. Datasets (AgeDB-30, CelebA) and pretrained AdaFace checkpoints are
downloaded by `scripts/1_download.sh` and are subject to their own terms of use.

## Citation

If you find this code useful, please cite our paper:

```bibtex
@ARTICLE{10979288,
  author={Jang, Jonggyu and Lyu, Hyeonsu and Hwang, Seongjin and Yang, Hyun Jong},
  journal={IEEE Transactions on Neural Networks and Learning Systems}, 
  title={Unveiling Hidden Visual Information: A Reconstruction Attack Against Adversarial Visual Information Hiding}, 
  year={2025},
  volume={36},
  number={9},
  pages={17154-17168},
  keywords={Visualization;Image reconstruction;Encryption;Cryptography;Servers;Security;Machine learning;Privacy;Image recognition;Data models;Adversarial examples;data reconstruction (DR) attack;face recognition;image recognition;person re-identification},
  doi={10.1109/TNNLS.2025.3555248}}
```
