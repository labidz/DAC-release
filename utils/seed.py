"""Deterministic seeding.

Every entrypoint script calls seed_everything() before constructing the
model, dataloaders, or optimizer, so a given config + seed reproduces the
same train/val/test split, weight init, and augmentation stream.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic_cudnn: bool = True) -> None:
    """Seed python, numpy, and torch (CPU + all CUDA devices).

    Args:
        seed: integer seed shared across all RNGs.
        deterministic_cudnn: if True, disables cuDNN autotuning/benchmarking
            in favor of deterministic kernels. This trades a small amount
            of throughput for run-to-run determinism on a fixed GPU model.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Pass to DataLoader(worker_init_fn=...) so each dataloader worker
    process gets a distinct, seed-derived RNG state instead of inheriting
    an identical fork state (which silently de-randomizes augmentations
    across workers)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
