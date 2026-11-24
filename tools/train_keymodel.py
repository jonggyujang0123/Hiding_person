"""Step 2. Train the defender's key model (U-Net) on AgeDB-30 images.

The key model is an image-to-image U-Net trained as an auto-encoder with an
L1 + LSGAN loss. AVIH (step 3) later encrypts images so that this key model
restores them while the encrypted image stays noise-like.
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataloader.get_dataloader import get_dataloader
from model.keymodel import Discriminator, GeneratorUNet


def parser():
    p = argparse.ArgumentParser(description='Train key model')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--dataset', type=str, default='agedb_30')
    p.add_argument('--batch_size', type=int, default=128)
    args = p.parse_args()
    args.img_only = True
    return args


def main():
    args = parser()
    train_loader = get_dataloader(args)

    G = GeneratorUNet().cuda()
    D = Discriminator().cuda()

    criterionL1 = nn.L1Loss().cuda()
    criterionMSE = nn.MSELoss().cuda()
    g_optimizer = optim.Adam(G.parameters(), lr=3e-5, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(D.parameters(), lr=3e-5, betas=(0.5, 0.999))

    os.makedirs('./checkpoint', exist_ok=True)
    for epoch in range(args.epochs):
        for img in tqdm(train_loader, desc=f'epoch {epoch + 1}/{args.epochs}', leave=False):
            img = img.cuda()
            fake = G(img)

            # Discriminator
            pred_fake = D(fake.detach())
            loss_d_fake = criterionMSE(pred_fake, torch.zeros_like(pred_fake))
            pred_real = D(img)
            real_label = torch.ones_like(pred_real)
            loss_d_real = criterionMSE(pred_real, real_label)
            loss_d = (loss_d_fake + loss_d_real) * 0.5
            D.zero_grad()
            loss_d.backward()
            d_optimizer.step()

            # Generator
            pred_fake = D(fake)
            loss_g = criterionMSE(pred_fake, real_label) + criterionL1(fake, img) * 10
            G.zero_grad()
            D.zero_grad()
            loss_g.backward()
            g_optimizer.step()

        print(f'Epoch [{epoch + 1}/{args.epochs}] d_loss: {loss_d.item():.4f}, g_loss: {loss_g.item():.4f}')
        torch.save(G.state_dict(), f'./checkpoint/key_model_{args.dataset}_G.pth')


if __name__ == '__main__':
    main()
