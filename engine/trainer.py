"""Trainer — implements Algorithm 1 from the DAC paper.

Training protocol (Sec. 4.2):
  optimizer : AdamW  lr=1e-4, weight_decay=0.01
  scheduler : CosineAnnealingLR
  max epochs: 30
  early stop: patience=6, monitored on validation loss
  batch size : 32
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from losses import DACLoss
from utils.metrics import accuracy, macro_f1, expected_calibration_error
import numpy as np


class EarlyStopping:
    def __init__(self, patience: int = 6, mode: str = "min"):
        self.patience = patience
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, metric: float, epoch: int) -> bool:
        """Returns True if training should stop."""
        improved = (self.mode == "min" and metric < self.best) or \
                   (self.mode == "max" and metric > self.best)
        if improved:
            self.best = metric
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
        return self.counter >= self.patience


class Trainer:
    """Encapsulates the full DAC training loop.

    Args:
        model:       DACModel instance.
        train_loader, val_loader: DataLoaders.
        criterion:   DACLoss instance.
        device:      torch device.
        save_dir:    directory to save best checkpoint and training log.
        max_epochs:  maximum training epochs (paper: 30).
        lr:          initial learning rate (paper: 1e-4).
        weight_decay: AdamW weight decay (paper: 0.01).
        patience:    early stopping patience (paper: 6).
        warmup_epochs: epochs of linear LR warmup before cosine decay.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: DACLoss,
        device: torch.device,
        save_dir: str | Path = "checkpoints",
        max_epochs: int = 30,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        patience: int = 6,
        warmup_epochs: int = 3,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_epochs = max_epochs
        self.patience = patience

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs - warmup_epochs, eta_min=1e-6
        )
        self.warmup_epochs = warmup_epochs
        self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.1, total_iters=warmup_epochs
        )

        self.early_stop = EarlyStopping(patience=patience, mode="min")
        self.history: list[dict] = []

    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0.0
        loss_parts = {"ce": 0.0, "ece": 0.0, "rel": 0.0, "div": 0.0}
        all_preds, all_labels = [], []
        t0 = time.time()

        for imgs, labels in self.train_loader:
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs = self.model(imgs)

            losses = self.criterion(
                outputs, labels, self.model.apc.prototypes
            )
            losses["total"].backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += losses["total"].item()
            for k in loss_parts:
                loss_parts[k] += losses[k].item()

            preds = outputs["probs"].argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        n = len(self.train_loader)
        return {
            "loss":      total_loss / n,
            "loss_ce":   loss_parts["ce"]  / n,
            "loss_ece":  loss_parts["ece"] / n,
            "loss_rel":  loss_parts["rel"] / n,
            "loss_div":  loss_parts["div"] / n,
            "acc":       accuracy(all_preds, all_labels),
            "f1":        macro_f1(all_preds, all_labels),
            "time_s":    time.time() - t0,
        }

    @torch.no_grad()
    def _val_epoch(self) -> dict:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels, all_probs = [], [], []

        for imgs, labels in self.val_loader:
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(imgs)
            losses  = self.criterion(
                outputs, labels, self.model.apc.prototypes
            )
            total_loss += losses["total"].item()

            probs  = outputs["probs"].cpu().numpy()
            preds  = probs.argmax(axis=1)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        n = len(self.val_loader)
        probs_arr = np.array(all_probs)
        return {
            "loss": total_loss / n,
            "acc":  accuracy(all_preds, all_labels),
            "f1":   macro_f1(all_preds, all_labels),
            "ece":  expected_calibration_error(probs_arr, all_labels),
        }

    # ------------------------------------------------------------------

    def fit(self) -> dict:
        """Run the full training loop.  Returns the best val metrics."""
        best_val_loss = float("inf")
        best_metrics  = {}

        for epoch in range(1, self.max_epochs + 1):
            train_stats = self._train_epoch(epoch)
            val_stats   = self._val_epoch()

            # LR scheduling
            if epoch <= self.warmup_epochs:
                self.warmup_scheduler.step()
            else:
                self.scheduler.step()

            # Logging
            row = {"epoch": epoch, "train": train_stats, "val": val_stats,
                   "lr": self.optimizer.param_groups[0]["lr"]}
            self.history.append(row)

            print(
                f"Epoch {epoch:3d}/{self.max_epochs}  "
                f"train_loss={train_stats['loss']:.4f}  "
                f"val_loss={val_stats['loss']:.4f}  "
                f"val_acc={val_stats['acc']:.4f}  "
                f"val_ece={val_stats['ece']:.4f}  "
                f"lr={row['lr']:.2e}"
            )

            # Save best checkpoint
            if val_stats["loss"] < best_val_loss:
                best_val_loss = val_stats["loss"]
                best_metrics  = val_stats.copy()
                best_metrics["epoch"] = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": self.model.state_dict(),
                        "optimizer_state": self.optimizer.state_dict(),
                        "val_metrics": val_stats,
                    },
                    self.save_dir / "best_checkpoint.pt",
                )

            # Early stopping
            if self.early_stop.step(val_stats["loss"], epoch):
                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {self.early_stop.best_epoch}."
                )
                break

        # Save training history
        with open(self.save_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return best_metrics
