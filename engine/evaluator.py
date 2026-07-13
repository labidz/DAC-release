"""Test-set evaluation producing all metrics reported in the DAC paper.

Returns accuracy, macro-F1, AUC, and ECE for the full test set, plus
the per-class F1 breakdown and reliability-diagram data.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from utils.metrics import (
    accuracy, macro_f1, multiclass_auc,
    expected_calibration_error, reliability_diagram_data,
)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    checkpoint_path: str | None = None,
) -> dict:
    """Run full evaluation on loader.

    Args:
        model:            DACModel (or any nn.Module returning outputs dict).
        loader:           DataLoader for the evaluation split.
        device:           torch device.
        checkpoint_path:  if provided, load weights before evaluating.

    Returns:
        dict with keys:
          "acc", "macro_f1", "auc", "ece",
          "per_class_f1",
          "reliability_diagram",
          "gate_weights_mean"  (mean [r_L, r_G] across test set),
          "all_preds", "all_labels", "all_probs".
    """
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint from {checkpoint_path} "
              f"(epoch {ckpt.get('epoch', '?')})")

    model.to(device).eval()

    all_probs, all_preds, all_labels = [], [], []
    gate_weights = []

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device)

        outputs = model(imgs)
        probs   = outputs["probs"].cpu().numpy()
        r       = outputs["r"].cpu().numpy()

        all_probs.extend(probs.tolist())
        all_preds.extend(probs.argmax(axis=1).tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        gate_weights.extend(r.tolist())

    probs_arr  = np.array(all_probs)
    labels_arr = np.array(all_labels)
    preds_arr  = np.array(all_preds)
    gw_arr     = np.array(gate_weights)

    # Per-class F1
    from sklearn.metrics import f1_score
    per_class_f1 = f1_score(labels_arr, preds_arr, average=None, zero_division=0)

    return {
        "acc":       accuracy(preds_arr, labels_arr),
        "macro_f1":  macro_f1(preds_arr, labels_arr),
        "auc":       multiclass_auc(probs_arr, labels_arr),
        "ece":       expected_calibration_error(probs_arr, labels_arr),
        "per_class_f1":       per_class_f1.tolist(),
        "reliability_diagram": reliability_diagram_data(probs_arr, labels_arr),
        "gate_weights_mean":  gw_arr.mean(axis=0).tolist(),   # [mean_r_L, mean_r_G]
        "all_preds":  preds_arr.tolist(),
        "all_labels": labels_arr.tolist(),
        "all_probs":  probs_arr.tolist(),
    }
