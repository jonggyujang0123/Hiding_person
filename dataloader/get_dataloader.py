import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from dataloader.utils import get_val_pair

FACE_DATA_PATH = './data/faces_emore'


class CustomImageDataset(Dataset):
    """Loads every .jpg/.png/.pt file under root_dir, sorted by integer file name."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = self._get_image_paths()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        if image_path.endswith('.pt'):
            return torch.load(image_path)
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image

    def _get_image_paths(self):
        image_paths = []
        for root, _, files in os.walk(self.root_dir):
            for file in files:
                if file.endswith((".jpg", ".png", ".pt")):
                    image_paths.append(os.path.join(root, file))
        try:
            image_paths = sorted(image_paths, key=lambda x: int(os.path.basename(x).split('.')[0]))
        except ValueError:
            image_paths = sorted(image_paths)
        return image_paths


class FRDataset_Pair(Dataset):
    """Verification pairs: images (2N, 3, 112, 112) in [-1, 1] (BGR), issame label per image."""

    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets.repeat(2)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


class FRDataset(Dataset):
    def __init__(self, inputs):
        self.inputs = inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


def get_dataloader(args):
    """AgeDB-30 loaders.

    args.img_only=True  -> all 12,000 images (key model training)
    args.data_type      -> 'gallery' (even indices), 'query' (odd indices) or 'all'
    """
    if args.dataset != 'agedb_30':
        raise ValueError(f'dataset not supported: {args.dataset}')
    origin, issame = get_val_pair(FACE_DATA_PATH, args.dataset)
    if args.img_only:
        return torch.utils.data.DataLoader(FRDataset(origin), batch_size=args.batch_size, shuffle=True)

    dataset = FRDataset_Pair(origin, issame)
    if args.data_type == 'all':
        subset = dataset
    elif args.data_type == 'query':
        subset = torch.utils.data.Subset(dataset, range(1, len(dataset), 2))
    elif args.data_type == 'gallery':
        subset = torch.utils.data.Subset(dataset, range(0, len(dataset), 2))
    else:
        raise ValueError(f'unknown data_type: {args.data_type}')
    return torch.utils.data.DataLoader(subset, batch_size=args.batch_size, shuffle=False)
