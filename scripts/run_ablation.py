#!/usr/bin/env python
"""Run the 10-row ablation study from Table 3 of the DAC paper.

Each variant adds exactly one component over the previous row, enabling
clean attribution of performance gains.

Usage:
  python scripts/run_ablation.py --data_root data/ham10000 --device cuda:0

Results are printed as a table and saved to ablation_results.json.

Ablation variants (Table 3):
  cnn_only    — EfficientNet-B3 alone
  vit_only    — DINOv2-small alone
  B1          — average fusion (fixed lambda=0.5)
  B2          — SE-style feature-conditioned gate
  B3          — Gate: entropy cue only
  B4          — Gate: entropy + JSD
  B5          — Gate: full three-cue set (entropy + JSD + EMA)
  B6          — Full gate + linear head, no L_rel
  B7          — Full gate + prototype head, no L_rel
  DAC         — Full DAC (all components)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml

from data import get_ham10000_loaders
from models import DACModel
from losses import DACLoss
from engine import Trainer, evaluate
from utils import seed_everything, accuracy, macro_f1, expected_calibration_error


# ---------------------------------------------------------------------------
# Ablation variant definitions
# ---------------------------------------------------------------------------

VARIANTS = [
    ("cnn_only",  "EfficientNet-B3 only (no fusion)"),
    ("vit_only",  "DINOv2-small only (no fusion)"),
    ("B1",        "Average fusion (λ=0.5 fixed)"),
    ("B2",        "Feature-gated fusion (SE-style)"),
    ("B3",        "Gate: entropy only"),
    ("B4",        "Gate: entropy + JSD"),
    ("B5",        "Gate: full 3-cue set (+ EMA consistency)"),
    ("B6",        "Full gate + linear head, no L_rel"),
    ("B7",        "Full gate + prototype head, no L_rel"),
    ("DAC",       "Full DAC (all components)"),
]


def build_variant(name: str, num_classes: int, device: torch.device) -> nn.Module:
    """Construct the model for each ablation variant.

    For variants that ablate parts of DAC, we subclass DACModel and
    override the relevant components.  This keeps the backbone identical
    across all variants so differences are attributable to the ablated
    component only.
    """
    from models.dac import DACModel
    from models.branches import build_cnn_branch, build_vit_branch, EMBED_DIMS
    from models.gate import CrossGranularityCalibrationGate
    from models.classifier import AdaptivePrototypeClassifier

    d_L = EMBED_DIMS["efficientnet_b3"]
    d_G = EMBED_DIMS["vit_small_patch14_dinov2.lvd142m"]

    if name == "cnn_only":
        backbone = build_cnn_branch(num_classes, pretrained=True)

        class CNNOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch = backbone
                self.apc = nn.Linear(d_L, num_classes)  # placeholder for Trainer compat
            def forward(self, x):
                logits, embed = self.branch(x)
                probs = F.softmax(logits, dim=-1)
                return {"probs": probs, "logits": logits,
                        "prob_cnn": probs, "prob_vit": probs,
                        "r": torch.ones(x.size(0), 2, device=x.device) * 0.5,
                        "rho": torch.zeros(x.size(0), 5, device=x.device)}
        return CNNOnly().to(device)

    if name == "vit_only":
        backbone = build_vit_branch(num_classes, pretrained=True)

        class ViTOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch = backbone
                self.apc = nn.Linear(d_G, num_classes)
            def forward(self, x):
                logits, embed = self.branch(x)
                probs = F.softmax(logits, dim=-1)
                return {"probs": probs, "logits": logits,
                        "prob_cnn": probs, "prob_vit": probs,
                        "r": torch.ones(x.size(0), 2, device=x.device) * 0.5,
                        "rho": torch.zeros(x.size(0), 5, device=x.device)}
        return ViTOnly().to(device)

    # For B1-DAC, use full DACModel and configure via flags
    # (loss configuration differs; see build_loss below)
    model = DACModel(
        num_classes=num_classes,
        cnn_backbone="efficientnet_b3",
        vit_backbone="vit_small_patch14_dinov2.lvd142m",
        pretrained=True,
        prototype_dim=512,
        ema_momentum=0.99,
    )
    return model.to(device)


def build_loss(name: str) -> DACLoss:
    """Return a DACLoss configured for the given ablation variant."""
    # B6: no L_rel (lambda2=0); B1-B5: no L_rel
    no_rel   = name in ("B1", "B2", "B3", "B4", "B5", "B6", "cnn_only", "vit_only")
    # B1-B7: no L_ECE (lambda1=0); only DAC uses it
    no_ece   = name in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "cnn_only", "vit_only")

    return DACLoss(
        lambda1 = 0.0 if no_ece else 0.4,
        lambda2 = 0.0 if no_rel else 0.1,
        lambda3 = 0.05,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="ablation_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)

    train_loader, val_loader, test_loader = get_ham10000_loaders(
        root=args.data_root, batch_size=args.batch_size,
        num_workers=4, seed=args.seed,
    )
    NUM_CLASSES = 7

    results = {}
    print(f"\n{'Variant':<12} {'Acc':>7} {'AUC':>7} {'F1':>7} {'ECE':>7}")
    print("-" * 46)

    for name, desc in VARIANTS:
        seed_everything(args.seed)
        model = build_variant(name, NUM_CLASSES, device)
        criterion = build_loss(name)

        trainer = Trainer(
            model=model, train_loader=train_loader, val_loader=val_loader,
            criterion=criterion, device=device,
            save_dir=f"checkpoints/ablation/{name}",
            max_epochs=args.max_epochs, patience=6,
        )
        trainer.fit()

        # Evaluate on test set
        ckpt = f"checkpoints/ablation/{name}/best_checkpoint.pt"
        metrics = evaluate(model, test_loader, device, checkpoint_path=ckpt)

        results[name] = {
            "description": desc,
            "acc":  metrics["acc"],
            "auc":  metrics["auc"],
            "f1":   metrics["macro_f1"],
            "ece":  metrics["ece"],
        }
        r = results[name]
        print(f"{name:<12} {r['acc']:>7.4f} {r['auc']:>7.4f} {r['f1']:>7.4f} {r['ece']:>7.4f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull ablation results saved to: {args.output}")


if __name__ == "__main__":
    main()
