"""HAM10000 skin lesion dataset.

Download (publicly available):
  https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

Expected directory layout after download:
  <root>/
    HAM10000_images_part_1/   (*.jpg)
    HAM10000_images_part_2/   (*.jpg)
    HAM10000_metadata.csv

Split: 80/10/10 stratified by dx label (paper, Sec. 4.1):
  train : 7 009 images
  val   : 1 002 images
  test  : 1 004 images

Class labels (dx column → integer):
  0 nv    1 mel   2 bkl   3 bcc   4 akiec   5 vasc   6 df
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T


# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------

LABEL_MAP = {
    "nv": 0, "mel": 1, "bkl": 2, "bcc": 3,
    "akiec": 4, "vasc": 5, "df": 6,
}
NUM_CLASSES = 7


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def _train_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size + 32, img_size + 32)),
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def _eval_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HAM10000Dataset(Dataset):
    """PyTorch Dataset for HAM10000.

    Args:
        root:      path to the dataset root directory.
        split:     "train", "val", or "test".
        transform: torchvision transform; if None, eval transform is used.
        seed:      random seed for the stratified split.
        img_size:  resize target (default 224).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform=None,
        seed: int = 42,
        img_size: int = 224,
    ):
        root = Path(root)
        assert split in ("train", "val", "test"), f"Unknown split: {split}"

        meta = pd.read_csv(root / "HAM10000_metadata.csv")
        meta["label"] = meta["dx"].map(LABEL_MAP)

        # Locate images across both part directories
        img_dirs = [
            root / "HAM10000_images_part_1",
            root / "HAM10000_images_part_2",
        ]
        img_paths: dict[str, Path] = {}
        for d in img_dirs:
            if d.exists():
                for p in d.iterdir():
                    img_paths[p.stem] = p

        meta["path"] = meta["image_id"].map(img_paths)
        meta = meta.dropna(subset=["path"]).reset_index(drop=True)

        # Stratified 80 / 10 / 10 split
        idx = np.arange(len(meta))
        labels = meta["label"].values
        train_idx, temp_idx = train_test_split(
            idx, test_size=0.20, stratify=labels, random_state=seed
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.50,
            stratify=labels[temp_idx], random_state=seed
        )

        split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
        self.df = meta.iloc[split_map[split]].reset_index(drop=True)
        self.transform = transform or (
            _train_transform(img_size) if split == "train" else _eval_transform(img_size)
        )
        self.labels = self.df["label"].values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


# ---------------------------------------------------------------------------
# DataLoader factory (with class-balanced sampler for training)
# ---------------------------------------------------------------------------

def get_ham10000_loaders(
    root: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader) for HAM10000.

    Training loader uses WeightedRandomSampler to compensate for class
    imbalance (nv dominates at 66.9%; vasc/df combined < 3%).
    """
    from utils.seed import worker_init_fn

    train_ds = HAM10000Dataset(root, "train", seed=seed, img_size=img_size)
    val_ds   = HAM10000Dataset(root, "val",   seed=seed, img_size=img_size)
    test_ds  = HAM10000Dataset(root, "test",  seed=seed, img_size=img_size)

    # Class-balanced sampler
    class_counts = np.bincount(train_ds.labels, minlength=NUM_CLASSES).astype(float)
    sample_weights = 1.0 / class_counts[train_ds.labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=worker_init_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader
