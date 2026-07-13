#!/usr/bin/env python
"""Train DAC from a YAML config file.

Usage:
  python scripts/train.py --config configs/dac_a_ham10000.yaml
  python scripts/train.py --config configs/dac_a_kermany.yaml --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow importing from repo root regardless of CWD
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from data import get_ham10000_loaders, get_kermany_loaders
from models import DACModel
from losses import DACLoss
from engine import Trainer
from utils import seed_everything


def parse_args():
    p = argparse.ArgumentParser(description="Train DAC")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data_root", default=None,
                   help="Override dataset root from config (useful on HPC)")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["experiment"]["seed"])
    device = torch.device(args.device)

    # ---- data ----------------------------------------------------------
    ds_cfg = cfg["dataset"]
    root   = args.data_root or ds_cfg["root"]

    if ds_cfg["name"] == "ham10000":
        train_loader, val_loader, _ = get_ham10000_loaders(
            root        = root,
            batch_size  = ds_cfg["batch_size"],
            num_workers = ds_cfg["num_workers"],
            img_size    = ds_cfg["img_size"],
            seed        = cfg["experiment"]["seed"],
        )
    elif ds_cfg["name"] == "kermany":
        train_loader, val_loader, _ = get_kermany_loaders(
            root        = root,
            batch_size  = ds_cfg["batch_size"],
            num_workers = ds_cfg["num_workers"],
            img_size    = ds_cfg["img_size"],
        )
    else:
        raise ValueError(f"Unknown dataset: {ds_cfg['name']}")

    # ---- model ---------------------------------------------------------
    m_cfg = cfg["model"]
    model = DACModel(
        num_classes   = m_cfg["num_classes"],
        cnn_backbone  = m_cfg["cnn_backbone"],
        vit_backbone  = m_cfg["vit_backbone"],
        pretrained    = m_cfg["pretrained"],
        prototype_dim = m_cfg["prototype_dim"],
        ema_momentum  = m_cfg["ema_momentum"],
        img_size      = ds_cfg["img_size"],
    )

    # ---- loss ----------------------------------------------------------
    l_cfg  = cfg["loss"]
    criterion = DACLoss(
        lambda1 = l_cfg["lambda1"],
        lambda2 = l_cfg["lambda2"],
        lambda3 = l_cfg["lambda3"],
        n_bins  = l_cfg["n_bins"],
        eta     = l_cfg["eta"],
    )

    # ---- trainer -------------------------------------------------------
    t_cfg = cfg["training"]
    trainer = Trainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        criterion    = criterion,
        device       = device,
        save_dir     = cfg["output"]["save_dir"],
        max_epochs   = t_cfg["max_epochs"],
        lr           = t_cfg["lr"],
        weight_decay = t_cfg["weight_decay"],
        patience     = t_cfg["patience"],
        warmup_epochs= t_cfg["warmup_epochs"],
    )

    print(f"\n{'='*60}")
    print(f"  Experiment : {cfg['experiment']['name']}")
    print(f"  Device     : {device}")
    print(f"  Train size : {len(train_loader.dataset)}")
    print(f"  Val size   : {len(val_loader.dataset)}")
    print(f"{'='*60}\n")

    best = trainer.fit()
    print("\nBest validation metrics:")
    for k, v in best.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
