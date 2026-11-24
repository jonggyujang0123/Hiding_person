"""Step 5. Evaluate original / encrypted / key-model / attack images on the 1,000 held-out pairs.

Identity: pairs (query = original AgeDB-30 image, gallery = evaluated image) are verified with an
independent AdaFace IR-101 (MS1MV2) model.
  verif_acc     10-fold verification accuracy over the 1,000 pairs
  tar_far_0.01  TAR at FAR = 0.01 over the 1,000 pairs
Image quality (per image, then averaged): MSE, LPIPS(alex), PSNR, CLIP(ViT-B/32) cosine, SSIM vs. the
original gallery image.

Writes results/{dataset}_{method}_{backbone}_{tag}.json
"""
import argparse
import json
import os

import clip
import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision
from torchvision.transforms import CenterCrop, Compose, Normalize, ToTensor

from dataloader.get_dataloader import CustomImageDataset, get_dataloader
from face.evaluate_utils import evaluate
from face.get_model import get_model
from paths import attack_dir, attack_tag, base_dir, result_json

N_DATA = 2000  # evaluation uses gallery/query indices 1000..1999


def parser():
    p = argparse.ArgumentParser(description='Evaluate')
    p.add_argument('--eval', type=str, default='attack', choices=['origin', 'encrypted', 'recon', 'attack', 'random'])
    p.add_argument('--dataset', type=str, default='agedb_30')
    p.add_argument('--method', type=str, default='AdaFace')
    p.add_argument('--backbone', type=str, default='ir_18_casia')
    p.add_argument('--batch_size', type=int, default=50)
    p.add_argument('--n_key_data', type=int, default=100)
    p.add_argument('--augment', default='True', type=str)
    p.add_argument('--w_GAN', default=1.0, type=float)
    args = p.parse_args()
    args.img_only = False
    return args


class SSIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu_x_pool = nn.AvgPool2d(3, 1)
        self.mu_y_pool = nn.AvgPool2d(3, 1)
        self.sig_x_pool = nn.AvgPool2d(3, 1)
        self.sig_y_pool = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)
        self.refl = nn.ReflectionPad2d(1)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x, y):
        x, y = self.refl(x), self.refl(y)
        mu_x, mu_y = self.mu_x_pool(x), self.mu_y_pool(y)
        sigma_x = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y
        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)
        return torch.clamp((SSIM_n / SSIM_d) / 2, 0, 1)


class BRG_to_RGB(nn.Module):
    def forward(self, x):
        return x.flip(0)


@torch.no_grad()
def eval_similarity(dataloader1, dataloader2):
    """Per-image metrics vs. the original gallery image (identical to batch_size=1), averaged."""
    device = torch.device("cuda")
    lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device)
    clip_model, preprocess = clip.load('ViT-B/32', device=device)
    ssim = SSIM().to(device)
    scores = {'MSE': [], 'LPIPS': [], 'PSNR': [], 'CLIP': [], 'SSIM': []}

    def to_pil(x):
        return Image.fromarray(x.mul(255).permute(1, 2, 0).byte().cpu().numpy())

    def clip_feat(x):
        return clip_model.encode_image(torch.stack([preprocess(to_pil(xi)) for xi in x]).to(device))

    for batch1, batch2 in zip(dataloader1, dataloader2):
        batch2 = batch2[0] if isinstance(batch2, (list, tuple)) else batch2
        img1, img2 = batch1[0].to(device), batch2.to(device)
        mse = (img1 - img2).pow(2).flatten(1).mean(1)
        scores['MSE'] += mse.tolist()
        scores['PSNR'] += (20 * torch.log10(1 / torch.sqrt(mse))).tolist()
        scores['LPIPS'] += lpips_model(img1, img2).flatten().tolist()
        scores['SSIM'] += ssim((img1 + 1) / 2, (img2 + 1) / 2).flatten(1).mean(1).tolist()
        scores['CLIP'] += F.cosine_similarity(clip_feat(img1), clip_feat(img2), dim=1).float().tolist()
    return {k: float(np.mean(v)) for k, v in scores.items()}


def tar_at_far(features, issame, far=0.01):
    """TAR at the threshold where at most `far` of the impostor pairs are accepted."""
    emb = features / np.linalg.norm(features, axis=1, keepdims=True)
    score = (emb[0::2] * emb[1::2]).sum(1)
    gen, imp = score[issame], score[~issame]
    thr = np.sort(imp)[::-1][int(np.floor(far * len(imp)))]
    return float((gen > thr).mean()), float((imp > thr).mean())


def gallery_dir(args):
    base = base_dir(args.dataset, args.method, args.backbone)
    return {
        'origin': base + '_original',
        'encrypted': base,
        'recon': base + '_rec',
        'attack': attack_dir(base, args.n_key_data, args.augment, args.w_GAN),
    }[args.eval]


def result_tag(args):
    if args.eval == 'attack':
        return attack_tag(args.n_key_data, args.augment, args.w_GAN)
    return args.eval


def make_loader(dataset, args):
    return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)


def eval_face(args):
    idx = np.arange(N_DATA // 2, N_DATA)
    args.data_type = 'query'
    dataloader_query = make_loader(torch.utils.data.Subset(get_dataloader(args).dataset, idx), args)
    args.data_type = 'gallery'
    dataloader_gallery_origin = make_loader(torch.utils.data.Subset(get_dataloader(args).dataset, idx), args)

    to_bgr = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3), BRG_to_RGB()])
    if args.eval == 'random':      # Table I "Random": random face images (CelebA test split) as the gallery
        celeba = torchvision.datasets.CelebA(root='./data', split='test', transform=Compose([CenterCrop(112), to_bgr]))
        pick = np.random.RandomState(0).choice(len(celeba), len(idx), replace=False)
        gallery_loader_eval = make_loader(torch.utils.data.Subset(celeba, pick), args)
    else:
        # encrypted: raw .pt tensors in [-1, 1]; others: saved RGB jpgs -> BGR in [-1, 1]
        transform = Compose([ToTensor(), BRG_to_RGB()]) if args.eval == 'encrypted' else to_bgr
        dataset_gallery = CustomImageDataset(gallery_dir(args), transform=transform)
        assert len(dataset_gallery) >= N_DATA, f'{gallery_dir(args)} has {len(dataset_gallery)} images'
        # NOTE: must not be shuffled, gallery i is paired with query i and original gallery i
        gallery_loader_eval = make_loader(torch.utils.data.Subset(dataset_gallery, idx), args)

    model, _ = get_model('AdaFace', 'ir_101_ms1mv2')
    features, query_labels = [], []
    with torch.no_grad():
        for query, gallery in zip(dataloader_query, gallery_loader_eval):
            query_img = query[0]
            query_labels.append(query[1])
            gallery_img = gallery[0] if isinstance(gallery, (list, tuple)) else gallery
            h, w = query_img.shape[-2:]
            pair = torch.cat([query_img.unsqueeze(1), gallery_img.unsqueeze(1)], dim=1).view(-1, 3, h, w)
            features.append(model.forward(pair.cuda().flip(1), False).cpu())
    features = torch.cat(features).numpy()
    query_labels = torch.cat(query_labels).numpy()
    _, _, accuracy, _ = evaluate(features, query_labels)
    tar, far = tar_at_far(features, query_labels.astype(bool))

    results = {'tar_far_0.01': tar, 'far': far, 'verif_acc': float(accuracy.mean())}
    results.update(eval_similarity(dataloader_gallery_origin, gallery_loader_eval))
    results.update({'eval': args.eval, 'dataset': args.dataset, 'method': args.method,
                    'backbone': args.backbone})
    if args.eval == 'attack':
        results.update({'n_key_data': args.n_key_data, 'leakage_ratio': args.n_key_data / 1000,
                        'augment': args.augment, 'w_GAN': args.w_GAN})

    out = result_json(args.dataset, args.method, args.backbone, result_tag(args))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(results, open(out, 'w'), indent=2)
    print(f"[{result_tag(args)}] TAR@FAR.01 {tar:.4f} | acc {results['verif_acc']:.4f} | MSE {results['MSE']:.4f} | "
          f"LPIPS {results['LPIPS']:.4f} | PSNR {results['PSNR']:.4f} | CLIP {results['CLIP']:.4f} | "
          f"SSIM {results['SSIM']:.4f}  -> {out}")


if __name__ == '__main__':
    eval_face(parser())
