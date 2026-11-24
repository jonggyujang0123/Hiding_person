"""Step 4. Data-reconstruction attack against AVIH (the paper's method).

Threat model: an honest-but-curious cloud server
  * has white-box access to the service FR model,
  * sees encrypted images; `n_key_data` of them (leakage) were encrypted with the
    same key model, and the attacker trains on these,
  * has an unlabeled auxiliary face dataset (CelebA) as an image prior.

The attacker trains its own key model G (U-Net, random init) for 1,600 steps with
  * augmented identity loss 30 * ||F(T(G(x_adv))) - F(x_adv)||_2 (Eq. 7, 12),
    T = random flip, padding of 5 px, random crop          (--augment True)
  * GAN prior vs. CelebA, LSGAN loss                       (--w_GAN > 0)
  * batch: min(n_key_data, 16) leaked images + the rest CelebA (16 + 1 at 10%)
then applies G to all 2,000 encrypted images.

Leakage ratio = n_key_data / 1000 (the attacker-side split is gallery images 0..999),
e.g. --n_key_data 100 -> 10%.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

from dataloader.get_dataloader import CustomImageDataset
from face.get_model import get_model
from model.keymodel import Discriminator, GeneratorUNet, weights_init_normal
from paths import attack_dir, base_dir

NUM_DATA = 2000


def parser():
    p = argparse.ArgumentParser(description='Reconstruction attack against AVIH')
    p.add_argument('--total_steps', type=int, default=1600)
    p.add_argument('--dataset', type=str, default='agedb_30')
    p.add_argument('--method', type=str, default='AdaFace')
    p.add_argument('--backbone', type=str, default='ir_18_casia')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--n_key_data', type=int, default=100, help='# leaked images (100 = 10%%)')
    p.add_argument('--augment', default='True', type=str, help='augmented identity loss (True/False)')
    p.add_argument('--w_GAN', default=1.0, type=float, help='>0 enables the GAN prior')
    args = p.parse_args()
    args.n_sample = min(args.n_key_data, args.batch_size)  # leaked images per step
    args.n_helper = args.batch_size - args.n_sample + 1    # CelebA images per step
    args.size = (112, 112)
    return args


class Attack_augmentation(nn.Module):
    def __init__(self, augment='True', pad=5):
        super().__init__()
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Pad((pad, pad)),
            transforms.RandomCrop((112, 112)),
        ])
        self.augment = augment

    def forward(self, img):
        return self.transform(img) if self.augment == 'True' else img


@torch.no_grad()
def save_img(args, G, loader):
    G.eval()
    out_dir = attack_dir(base_dir(args.dataset, args.method, args.backbone),
                         args.n_key_data, args.augment, args.w_GAN)
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for img in loader:
        img_f = G(img.cuda()).cpu()
        img_f_np = ((img_f + 1) / 2).permute(0, 2, 3, 1).numpy()
        for i in range(len(img_f)):
            plt.imsave(f'{out_dir}/{count}.jpg', np.clip(img_f_np[i], 0, 1))
            count += 1
    G.train()
    print(f'saved {count} reconstructions to {out_dir}')


def main():
    args = parser()
    print(f"Attack: {args.dataset} {args.method}_{args.backbone} leakage={args.n_key_data} "
          f"augment={args.augment} w_GAN={args.w_GAN} batch={args.n_sample}+{args.n_helper}")

    G = GeneratorUNet().cuda()
    D = Discriminator(is_big=True).cuda()
    model, _ = get_model(args.method, args.backbone)  # white-box service model

    # Encrypted images (attacker sees all; trains on the first n_key_data)
    root_dir = base_dir(args.dataset, args.method, args.backbone)
    dataset_adv = CustomImageDataset(root_dir)
    dataset_adv = torch.utils.data.Subset(dataset_adv, np.arange(NUM_DATA))
    dataloader_adv_origin = torch.utils.data.DataLoader(dataset_adv, batch_size=args.batch_size, shuffle=False)
    dataset_key = torch.utils.data.Subset(dataset_adv, np.arange(args.n_key_data))
    dataloader_adv = torch.utils.data.DataLoader(dataset_key, batch_size=args.n_sample, shuffle=True)

    # Auxiliary dataset (CelebA)
    transform = transforms.Compose([
        transforms.CenterCrop((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset_aux = torchvision.datasets.CelebA(root='./data', split='train', transform=transform)
    dataloader_aux = torch.utils.data.DataLoader(dataset_aux, batch_size=args.n_helper, shuffle=True)

    augment = Attack_augmentation(augment=args.augment).cuda()
    optimizer_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion_GAN = nn.MSELoss()

    set_aux, set_adv = iter(dataloader_aux), iter(dataloader_adv)
    G.apply(weights_init_normal)
    D.apply(weights_init_normal)
    pbar = tqdm(range(args.total_steps))
    for step in pbar:
        G.zero_grad()
        try:
            adv = next(set_adv)
        except StopIteration:
            set_adv = iter(dataloader_adv)
            adv = next(set_adv)
        adv = adv.cuda()

        if args.w_GAN > 0:
            try:
                img_r = next(set_aux)
            except StopIteration:
                set_aux = iter(dataloader_aux)
                img_r = next(set_aux)
            img_r = img_r[0].cuda()

        img_f = G(adv)

        # Discriminator: CelebA (real) vs reconstructions (fake)
        if args.w_GAN > 0:
            D.zero_grad()
            D_real = D(F.interpolate(img_r, (256, 256), mode='bilinear'))
            D_fake = D(F.interpolate(img_f.detach(), (256, 256), mode='bilinear'))
            loss_D = (criterion_GAN(D_real, torch.ones_like(D_real)) +
                      criterion_GAN(D_fake, torch.zeros_like(D_fake))) * 0.5
            loss_D.backward()
            optimizer_D.step()
        else:
            loss_D = torch.zeros(1)

        # Generator
        loss_G = 0.0
        if args.w_GAN > 0:
            D_fake = D(F.interpolate(img_f, (256, 256), mode='bilinear'))
            loss_G_discrim = criterion_GAN(D_fake, torch.ones_like(D_fake)) * 0.5
            loss_G = loss_G + loss_G_discrim
        else:
            loss_G_discrim = torch.zeros(1)

        service_feat_adv = model.forward(adv.flip(1), False).detach()
        feat = model.forward(augment(img_f[:args.n_sample]).flip(1), False)
        loss_G_id = (feat - service_feat_adv).norm(p=2, dim=1).mean()  # Eq. (7)
        loss_G = loss_G + 30.0 * loss_G_id                             # lambda_1 = 30, Eq. (12)

        loss_G.backward()
        optimizer_G.step()

        if step % 5 == 0:
            pbar.set_description(f'loss D: {loss_D.item():.4f}, loss G(GAN): {loss_G_discrim.item():.4f}, '
                                 f'loss G(id): {loss_G_id.item():.4f}')

    save_img(args, G, dataloader_adv_origin)


if __name__ == '__main__':
    main()
