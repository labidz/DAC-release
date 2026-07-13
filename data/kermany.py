"""Kermany Retinal OCT dataset.

Download (publicly available):
  https://www.kaggle.com/datasets/paultimothymooney/kermany2018

Expected directory layout:
  <root>/
    train/
      CNV/  DME/  DRUSEN/  NORMAL/
    val/
      CNV/  DME/  DRUSEN/  NORMAL/
    test/
      CNV/  DME/  DRUSEN/  NORMAL/

Splits from the official release (paper, Sec. 4.1):
  train : 83 484 images
  val   :  8 000 images (2 000 per class — balanced)
  test  :  1 000 images (  250 per class — balanced)

Label mapping:
  0 CNV   1 DME   2 DRUSEN   3 NORMAL
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


LABEL_MAP = {"CNV": 0, "DME": 1, "DRUSEN": 2, "NORMAL": 3}
NUM_CLASSES = 4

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
        T.Grayscale(num_output_channels=3),  # OCT scans are single-channel
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _eval_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class KermanyOCTDataset(Dataset):
    """PyTorch Dataset for the Kermany Retinal OCT benchmark.

    Args:
        root:      path to the dataset root (contains train/val/test dirs).
        split:     "train", "val", or "test".
        transform: torchvision transform; defaults to split-appropriate one.
        img_size:  target resolution (default 224).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform=None,
        img_size: int = 224,
    ):
        root = Path(root)
        assert split in ("train", "val", "test"), f"Unknown split: {split}"

        split_dir = root / split
        self.samples: list[tuple[Path, int]] = []
        for cls_name, label in LABEL_MAP.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Expected class dir: {cls_dir}")
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in (".jpeg", ".jpg", ".png"):
                    self.samples.append((p, label))

        self.transform = transform or (
            _train_transform(img_size) if split == "train" else _eval_transform(img_size)
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_kermany_loaders(
    root: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader) for Kermany OCT."""
    from utils.seed import worker_init_fn

    train_ds = KermanyOCTDataset(root, "train", img_size=img_size)
    val_ds   = KermanyOCTDataset(root, "val",   img_size=img_size)
    test_ds  = KermanyOCTDataset(root, "test",  img_size=img_size)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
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
