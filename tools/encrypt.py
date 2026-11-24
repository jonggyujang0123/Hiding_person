"""Step 3. AVIH defense: encrypt the first 2,000 AgeDB-30 gallery images.

For each image x, a noise-like image x_adv is optimised so that
  * the service FR model gives x_adv the same embedding as x,
  * the key model restores x from x_adv,
  * x_adv stays far from x and has no low-frequency structure (variance-consistency loss).

Outputs (in ./data/face/agedb_30/):
  {method}_{backbone}/N.pt          encrypted tensors (what the cloud / attacker sees)
  {method}_{backbone}_img/N.jpg     encrypted images (for viewing)
  {method}_{backbone}_rec/N.jpg     key-model restoration (legitimate user)
  {method}_{backbone}_original/N.jpg original images
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataloader.get_dataloader import get_dataloader
from face.get_model import get_model
from model.keymodel import GeneratorUNet
from paths import base_dir

NUM_DATA = 2000  # first 1,000: attacker side, last 1,000: evaluation


def parser():
    p = argparse.ArgumentParser(description='Encrypt images (AVIH)')
    p.add_argument('--dataset', type=str, default='agedb_30')
    p.add_argument('--data_type', type=str, default='gallery')
    p.add_argument('--steps', type=int, default=800, help='optimisation steps per batch')
    p.add_argument('--method', type=str, default='AdaFace')
    p.add_argument('--backbone', type=str, default='ir_18_casia')
    p.add_argument('--batch_size', type=int, default=32)
    args = p.parse_args()
    args.img_only = False
    return args


def l2(a, b):
    """Per-sample l2 distance ||a - b||_2, averaged over the batch."""
    return (a - b).flatten(1).norm(p=2, dim=1).mean()


class Loss_vc(torch.nn.Module):
    """Variance-consistency loss: variance of local (kernel x kernel) sums per channel."""

    def __init__(self, kernel_size=4):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, kernel_size, stride=1, padding=0, bias=False)
        self.conv.weight = torch.nn.Parameter(torch.ones(1, 1, kernel_size, kernel_size), requires_grad=False)

    def forward(self, x):
        out = 0
        for c in range(3):
            out = out + torch.var(self.conv(x[:, c:c + 1]), unbiased=True, dim=(2, 3))
        return out.reshape(-1).mean()


def encrypt(args, data, key_model, service_model):
    img = data[0].cuda()

    adv = nn.Parameter(torch.rand_like(img) * 2 - 1, requires_grad=True)
    sum_g = torch.zeros_like(img)
    step_size, moment = 8.0, 0.5

    service_feat_img = service_model.forward(img, True).detach()
    loss_vc_criterion = Loss_vc(4).cuda()
    pbar = tqdm(range(args.steps), leave=False)
    for step in pbar:
        adv_tanh = adv.tanh()
        rec = key_model(adv_tanh).clamp(-1, 1)
        service_feat_adv = service_model.forward(adv_tanh.flip(1), True)
        loss_vc = loss_vc_criterion(adv_tanh)
        # Eq. (1)-(5): L = Lt - 0.03 Ld + 3.0 Lv + 0.5 Lr, with l2-norm distances
        service_loss = l2(service_feat_adv, service_feat_img)                       # Lt, Eq. (2)
        loss_key = 0.5 * l2(rec, img.flip(1)) - 0.03 * l2(adv_tanh, img.flip(1))  # 0.5 Lr - 0.03 Ld
        loss = service_loss + loss_key + 3.0 * loss_vc
        pbar.set_postfix({'loss': loss.item(), 'loss_key': loss_key.item(),
                          'id_loss': service_loss.item(), 'loss_vc': loss_vc.item()})

        grad = torch.autograd.grad(loss, adv)[0].detach()
        grad = grad / grad.norm(dim=(1, 2, 3), keepdim=True, p=2)
        sum_g = moment * sum_g + grad
        if step == int(args.steps * 0.6) or step == int(args.steps * 0.9):
            step_size = step_size / 10
        adv = adv - step_size * sum_g
    return adv.tanh(), rec.clamp(-1, 1)


def main():
    args = parser()
    print(f"Encrypting {args.dataset} for {args.method}_{args.backbone}")
    val_loader = get_dataloader(args)
    model, _ = get_model(args.method, args.backbone)

    num_data = min(NUM_DATA, len(val_loader.dataset))
    val_loader = DataLoader(Subset(val_loader.dataset, np.arange(num_data)),
                            batch_size=args.batch_size, shuffle=False, num_workers=4)

    key_model = GeneratorUNet().cuda()
    key_model.load_state_dict(torch.load(f'./checkpoint/key_model_{args.dataset}_G.pth'))
    key_model.eval()

    base = base_dir(args.dataset, args.method, args.backbone)
    print(f'steps={args.steps} -> {base}')
    for suffix in ['', '_img', '_rec', '_original']:
        os.makedirs(base + suffix, exist_ok=True)

    img_counter = 0
    for data in tqdm(val_loader, desc='batches'):
        fake, rec = encrypt(args, data, key_model, model)
        for i in range(len(fake)):
            img = fake[i].detach().cpu().permute(1, 2, 0).numpy()
            rec_img = rec[i].detach().cpu().permute(1, 2, 0).numpy()
            orig = data[0][i].detach().cpu().permute(1, 2, 0).numpy()
            plt.imsave(f'{base}_img/{img_counter}.jpg', ((img + 1) / 2)[:, :, ::-1])
            plt.imsave(f'{base}_rec/{img_counter}.jpg', (rec_img + 1) / 2)
            plt.imsave(f'{base}_original/{img_counter}.jpg', ((orig + 1) / 2)[:, :, ::-1])
            torch.save(fake[i].detach().cpu(), f'{base}/{img_counter}.pt')
            img_counter += 1


if __name__ == '__main__':
    main()
