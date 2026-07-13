"""DAC training objective — Eq. (12) of the paper.

L_total = L_CE + lambda1 * L_ECE + lambda2 * L_rel + lambda3 * L_div

Components:
  L_CE   — cross-entropy on APC logits                      (standard)
  L_ECE  — differentiable soft-ECE over M=10 bins          (Eq. 13)
  L_rel  — reliability calibration loss                     (Eq. 14)
  L_div  — prototype diversity regulariser                  (Eq. 15)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Individual loss terms
# ---------------------------------------------------------------------------

class SoftECELoss(nn.Module):
    """Differentiable ECE approximation, Eq. (13).

    Uses soft (Gaussian) bin assignments to maintain differentiability
    through bin membership.  Temperature sigma controls assignment sharpness.
    """

    def __init__(self, n_bins: int = 10, sigma: float = 0.02):
        super().__init__()
        self.n_bins = n_bins
        self.sigma  = sigma
        bin_centers = torch.linspace(1 / (2 * n_bins), 1 - 1 / (2 * n_bins), n_bins)
        self.register_buffer("bin_centers", bin_centers)

    def forward(self, probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            probs:  (B, K) APC confidence scores.
            labels: (B,)  integer class labels.
        """
        confidences = probs.max(dim=1).values         # (B,)
        predictions = probs.argmax(dim=1)             # (B,)
        correct = (predictions == labels).float()     # (B,)

        # soft bin assignment weights: (B, n_bins)
        diffs = (confidences.unsqueeze(1) - self.bin_centers.unsqueeze(0)) ** 2
        weights = torch.exp(-diffs / (2 * self.sigma ** 2))
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        bin_conf = (weights * confidences.unsqueeze(1)).sum(dim=0) / (weights.sum(dim=0) + 1e-8)
        bin_acc  = (weights * correct.unsqueeze(1)).sum(dim=0) / (weights.sum(dim=0) + 1e-8)
        bin_n    = weights.sum(dim=0)

        ece = ((bin_n / bin_n.sum()) * (bin_conf - bin_acc).abs()).sum()
        return ece


class ReliabilityCalibrationLoss(nn.Module):
    """Reliability calibration loss, Eq. (14).

    Supervises the gate output r_L to approximate the oracle per-sample
    CNN weight lambda*(x) = epsilon_G / (epsilon_L + epsilon_G + eta).

    Args:
        eta: numerical stability constant (paper: 0.1).
    """

    def __init__(self, eta: float = 0.1):
        super().__init__()
        self.eta = eta

    def forward(
        self,
        r: torch.Tensor,         # (B, 2)  gate weights [r_L, r_G]
        pred_cnn: torch.Tensor,  # (B,)    CNN branch predicted classes
        pred_vit: torch.Tensor,  # (B,)    ViT branch predicted classes
        labels: torch.Tensor,    # (B,)    ground-truth labels
    ) -> torch.Tensor:
        eps_L = (pred_cnn != labels).float()   # 1 if CNN is wrong
        eps_G = (pred_vit != labels).float()   # 1 if ViT is wrong

        # Oracle CNN weight from Eq. (3)
        lambda_star = eps_G / (eps_L + eps_G + self.eta)   # (B,)

        r_L = r[:, 0]
        loss = ((r_L - lambda_star) ** 2).mean()
        return loss


class PrototypeDiversityLoss(nn.Module):
    """Prototype diversity regulariser, Eq. (15).

    Penalises prototype collapse by maximising pairwise distances.
    L_div = -sum_{j != k} log ||mu_j - mu_k||_2
    """

    def forward(self, prototypes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prototypes: (K, d) prototype matrix.
        """
        K = prototypes.size(0)
        loss = torch.tensor(0.0, device=prototypes.device)
        for j in range(K):
            for k in range(j + 1, K):
                dist = (prototypes[j] - prototypes[k]).norm(p=2).clamp_min(1e-8)
                loss = loss - dist.log()
        return loss


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------

class DACLoss(nn.Module):
    """Full DAC training objective, Eq. (12).

    Args:
        lambda1: weight for L_ECE  (paper: 0.4).
        lambda2: weight for L_rel  (paper: 0.1).
        lambda3: weight for L_div  (paper: 0.05).
        n_bins:  bins for soft ECE (paper: 10).
        eta:     stability constant for L_rel (paper: 0.1).
    """

    def __init__(
        self,
        lambda1: float = 0.4,
        lambda2: float = 0.1,
        lambda3: float = 0.05,
        n_bins:  int   = 10,
        eta:     float = 0.1,
    ):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3

        self.ce_loss  = nn.CrossEntropyLoss()
        self.ece_loss = SoftECELoss(n_bins=n_bins)
        self.rel_loss = ReliabilityCalibrationLoss(eta=eta)
        self.div_loss = PrototypeDiversityLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        labels:  torch.Tensor,
        prototypes: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute and return all loss components.

        Args:
            outputs:    forward() dict from DACModel.
            labels:     (B,) integer ground-truth class indices.
            prototypes: (K, d) APC prototype matrix (for L_div).

        Returns:
            dict with keys "total", "ce", "ece", "rel", "div".
        """
        probs    = outputs["probs"]
        logits   = outputs["logits"]
        prob_cnn = outputs["prob_cnn"]
        prob_vit = outputs["prob_vit"]
        r        = outputs["r"]

        pred_cnn = prob_cnn.argmax(dim=1)
        pred_vit = prob_vit.argmax(dim=1)

        l_ce  = self.ce_loss(logits, labels)
        l_ece = self.ece_loss(probs, labels)
        l_rel = self.rel_loss(r, pred_cnn, pred_vit, labels)
        l_div = self.div_loss(prototypes)

        total = l_ce + self.lambda1 * l_ece + self.lambda2 * l_rel + self.lambda3 * l_div

        return {
            "total": total,
            "ce":    l_ce,
            "ece":   l_ece,
            "rel":   l_rel,
            "div":   l_div,
        }
