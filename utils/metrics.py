"""Evaluation metrics used in DAC experiments.

All functions operate on plain Python lists or numpy / torch arrays so
they can be called both inside training loops and from offline analysis
scripts without extra conversion boilerplate.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def accuracy(preds: np.ndarray | list, labels: np.ndarray | list) -> float:
    """Top-1 accuracy."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    return float((preds == labels).mean())


def macro_f1(preds: np.ndarray | list, labels: np.ndarray | list) -> float:
    """Macro-averaged F1 across all classes."""
    return float(f1_score(labels, preds, average="macro", zero_division=0))


def multiclass_auc(probs: np.ndarray, labels: np.ndarray | list) -> float:
    """One-vs-rest macro AUC.

    Args:
        probs:  (N, K) softmax probability matrix.
        labels: (N,)  integer class indices.
    """
    labels = np.asarray(labels)
    n_classes = probs.shape[1]
    if n_classes == 2:
        return float(roc_auc_score(labels, probs[:, 1]))
    return float(
        roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    )


# ---------------------------------------------------------------------------
# Calibration metric — Expected Calibration Error (ECE)
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray | list,
    n_bins: int = 10,
) -> float:
    """Equal-width binning ECE (Eq. 13 in the DAC paper, evaluation version).

    Args:
        probs:  (N, K) softmax probability matrix.
        labels: (N,)  integer class indices.
        n_bins: number of equal-width confidence bins in [0, 1].

    Returns:
        Scalar ECE value.
    """
    labels = np.asarray(labels)
    confidences = probs.max(axis=1)          # predicted confidence
    predictions = probs.argmax(axis=1)       # predicted class
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc = accuracies[mask].mean()
        ece += (mask.sum() / n) * abs(avg_conf - avg_acc)

    return float(ece)


# ---------------------------------------------------------------------------
# Reliability-diagram data (for plotting, not training)
# ---------------------------------------------------------------------------

def reliability_diagram_data(
    probs: np.ndarray,
    labels: np.ndarray | list,
    n_bins: int = 10,
) -> dict:
    """Return per-bin accuracy, confidence, and sample counts for plotting.

    Returns:
        dict with keys "bin_centers", "bin_acc", "bin_conf", "bin_counts".
    """
    labels = np.asarray(labels)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, confs, counts = [], [], [], []

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        centers.append((lo + hi) / 2)
        if mask.sum() == 0:
            accs.append(0.0)
            confs.append((lo + hi) / 2)
            counts.append(0)
        else:
            accs.append(float(accuracies[mask].mean()))
            confs.append(float(confidences[mask].mean()))
            counts.append(int(mask.sum()))

    return {
        "bin_centers": np.array(centers),
        "bin_acc": np.array(accs),
        "bin_conf": np.array(confs),
        "bin_counts": np.array(counts),
    }
