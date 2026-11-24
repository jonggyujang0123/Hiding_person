"""Step 6. Qualitative figures.

  results/figures/qualitative.png          original | AVIH-protected | key model | attack (10%), held-out faces
  results/figures/leakage_qualitative.png  held-out faces reconstructed at each leakage ratio (cf. Fig. 7)
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from paths import RESULTS_DIR, attack_dir, base_dir  # noqa: E402

INK = '#0b0b0b'


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='agedb_30')
    p.add_argument('--method', default='AdaFace')
    p.add_argument('--backbone', default='ir_18_casia')
    p.add_argument('--leaks', default='10 30 100 700', help='leaked images out of 1,000')
    p.add_argument('--main_leak', type=int, default=100, help='leakage shown in qualitative.png')
    p.add_argument('--augment', default='True')
    p.add_argument('--w_GAN', type=float, default=1.0)
    p.add_argument('--indices', default='1000,1767,1808,1909,1602,1401', help='held-out gallery indices')
    return p.parse_args()


def grid(cells, labels, title, out, label_on='top'):
    """cells[r][c] = image path; labels label the columns (top) or rows (left)."""
    nr, nc = len(cells), len(cells[0])
    w, h = (1.7, 1.75) if label_on == 'top' else (1.5, 1.55)
    fig, axes = plt.subplots(nr, nc, figsize=(w * nc + (0.9 if label_on == 'left' else 0), h * nr),
                             facecolor='white')
    for r in range(nr):
        for c in range(nc):
            ax = axes[r, c]
            ax.imshow(Image.open(cells[r][c]))
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if label_on == 'top' and r == 0:
                ax.set_title(labels[c], fontsize=10, color=INK)
            if label_on == 'left' and c == 0:
                ax.set_ylabel(labels[r], fontsize=9.5, color=INK)
    fig.suptitle(title, fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f'figure -> {out}')


def main():
    args = parser()
    base = base_dir(args.dataset, args.method, args.backbone)
    idx = [int(i) for i in args.indices.split(',')]
    fig_dir = f'{RESULTS_DIR}/figures'
    os.makedirs(fig_dir, exist_ok=True)

    def attack(n):
        return attack_dir(base, n, args.augment, args.w_GAN)

    def pct(n):
        return f'{n / 10:g}%'

    cols = [('Original', base + '_original'), ('Protected (AVIH)', base + '_img'),
            ('Key model\n(legit. user)', base + '_rec'),
            (f'Attack\n({pct(args.main_leak)} leaked)', attack(args.main_leak))]
    grid([[f'{d}/{i}.jpg' for _, d in cols] for i in idx], [c for c, _ in cols],
         f'AgeDB-30 held-out faces - {args.method} {args.backbone}', f'{fig_dir}/qualitative.png')

    rows = [('Original', base + '_original')] + [(f'{pct(n)} leaked', attack(n))
                                                 for n in map(int, args.leaks.split())]
    grid([[f'{d}/{i}.jpg' for i in idx] for _, d in rows], [r for r, _ in rows],
         f'Attack reconstructions vs. leakage - AgeDB-30 held-out faces',
         f'{fig_dir}/leakage_qualitative.png', label_on='left')


if __name__ == '__main__':
    main()
