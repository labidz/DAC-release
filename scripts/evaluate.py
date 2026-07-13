#!/usr/bin/env python
"""Evaluate a trained DAC checkpoint on the test split.

Usage:
  python scripts/evaluate.py \
    --config configs/dac_a_ham10000.yaml \
    --checkpoint checkpoints/dac_a_ham10000/best_checkpoint.pt

Prints all metrics from the paper (Acc, AUC, Macro-F1, ECE, per-class F1)
and saves a JSON results file alongside the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from data import get_ham10000_loaders, get_kermany_loaders
from models import DACModel
from engine import evaluate
from utils import seed_everything


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate DAC checkpoint")
    p.add_argument("--config",     required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data_root",  default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["experiment"]["seed"])
    device = torch.device(args.device)

    ds_cfg = cfg["dataset"]
    root   = args.data_root or ds_cfg["root"]

    if ds_cfg["name"] == "ham10000":
        _, _, test_loader = get_ham10000_loaders(
            root=root, batch_size=ds_cfg["batch_size"],
            num_workers=ds_cfg["num_workers"], img_size=ds_cfg["img_size"],
            seed=cfg["experiment"]["seed"],
        )
    elif ds_cfg["name"] == "kermany":
        _, _, test_loader = get_kermany_loaders(
            root=root, batch_size=ds_cfg["batch_size"],
            num_workers=ds_cfg["num_workers"], img_size=ds_cfg["img_size"],
        )
    else:
        raise ValueError(f"Unknown dataset: {ds_cfg['name']}")

    m_cfg = cfg["model"]
    model = DACModel(
        num_classes   = m_cfg["num_classes"],
        cnn_backbone  = m_cfg["cnn_backbone"],
        vit_backbone  = m_cfg["vit_backbone"],
        pretrained    = False,          # weights loaded from checkpoint
        prototype_dim = m_cfg["prototype_dim"],
        ema_momentum  = m_cfg["ema_momentum"],
        img_size      = ds_cfg["img_size"],
    )

    results = evaluate(model, test_loader, device, checkpoint_path=args.checkpoint)

    # Drop raw arrays before printing / saving (keep summary metrics only)
    summary = {k: v for k, v in results.items()
               if k not in ("all_preds", "all_labels", "all_probs", "reliability_diagram")}

    print(f"\n{'='*50}")
    print(f"  Results — {cfg['experiment']['name']}")
    print(f"{'='*50}")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:25s}: {v:.4f}")
        else:
            print(f"  {k:25s}: {v}")

    out_path = Path(args.checkpoint).parent / "test_results.json"
    with open(out_path, "w") as f:
        # Save full results including reliability diagram arrays
        json.dump(
            {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in results.items()
             if k not in ("all_preds", "all_labels", "all_probs")},
            f, indent=2
        )
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
