"""Cross-Granularity Calibration Gate (CGCG).

Implements Eqs. (4)-(9) of the DAC paper:
  - Predictive entropy per branch    H_b(x)        (Eq. 4)
  - Inter-branch Jensen-Shannon div  D(x)           (Eq. 5)
  - EMA feature consistency          C_b(x)         (Eqs. 6-7)
  - Reliability vector               rho(x) ∈ R^5  (Eq. 8)
  - Per-sample fusion weights        [r_L, r_G]     (Eq. 9)

The CGCG operates on five scalar reliability cues per sample:
  [H_L, H_G, D, C_L, C_G]
and maps them through a lightweight 3-layer MLP to produce
softmax-normalized per-branch weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.ema import EMABank


def _entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Shannon entropy of a probability distribution along dim=-1.

    Args:
        p: (B, K) probability simplex (post-softmax).
    Returns:
        H: (B,) entropy per sample.
    """
    return -(p * (p + eps).log()).sum(dim=-1)


def _jsd(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence between two distributions, Eq. (5).

    JSD ∈ [0, log 2]; symmetric; equals 0 iff p == q.

    Args:
        p, q: (B, K) probability distributions.
    Returns:
        D: (B,) JSD per sample.
    """
    m = 0.5 * (p + q)
    kl_pm = (p * ((p + eps) / (m + eps)).log()).sum(dim=-1)
    kl_qm = (q * ((q + eps) / (m + eps)).log()).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


class CrossGranularityCalibrationGate(nn.Module):
    """Lightweight reliability-based fusion gate (Sec. 3.3 of the paper).

    Architecture of MLP_r: R^5 -> R^2:
        Linear(5, 256) -> ReLU -> Dropout(0.1)
        Linear(256, 128) -> ReLU -> Dropout(0.1)
        Linear(128, 64) -> ReLU
        Linear(64, 2)
    followed by softmax to obtain [r_L, r_G].

    Total parameters: ~80k (negligible relative to backbone).
    """

    def __init__(
        self,
        embed_dim_cnn: int,
        embed_dim_vit: int,
        ema_momentum: float = 0.99,
    ):
        super().__init__()

        # EMA banks — one per branch (Eqs. 6-7)
        self.ema_cnn = EMABank(embed_dim_cnn, momentum=ema_momentum)
        self.ema_vit = EMABank(embed_dim_vit, momentum=ema_momentum)

        # MLP_r : R^5 -> R^2 (Eq. 9)
        self.mlp = nn.Sequential(
            nn.Linear(5, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        prob_cnn: torch.Tensor,   # (B, K) post-softmax
        prob_vit: torch.Tensor,   # (B, K) post-softmax
        embed_cnn: torch.Tensor,  # (B, d_L)
        embed_vit: torch.Tensor,  # (B, d_G)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-sample fusion weights and the fused embedding.

        Returns:
            r:     (B, 2) softmax weights [r_L, r_G] (Eq. 9).
            rho:   (B, 5) reliability cue vector (Eq. 8) — stored for
                   the Lrel loss computation in the training loop.
            fused: (B, d_L + d_G) concatenated weighted embeddings
                   per Eq. (10): r_L * z_L || r_G * z_G.
                   (The APC projects this to a unified d via its input
                    projection layer — see AdaptivePrototypeClassifier.)
        """
        # ---- reliability cues ----------------------------------------
        H_L = _entropy(prob_cnn)                        # (B,)
        H_G = _entropy(prob_vit)                        # (B,)
        D   = _jsd(prob_cnn, prob_vit)                  # (B,)
        C_L = self.ema_cnn(embed_cnn.detach())          # (B,)
        C_G = self.ema_vit(embed_vit.detach())          # (B,)

        # rho in Eq. (8)
        rho = torch.stack([H_L, H_G, D, C_L, C_G], dim=1)  # (B, 5)

        # ---- MLP_r -> softmax weights --------------------------------
        r = F.softmax(self.mlp(rho), dim=-1)             # (B, 2)
        r_L = r[:, 0].unsqueeze(1)                        # (B, 1)
        r_G = r[:, 1].unsqueeze(1)                        # (B, 1)

        # ---- weighted fusion, Eq. (10) -------------------------------
        fused = torch.cat([r_L * embed_cnn, r_G * embed_vit], dim=1)

        return r, rho, fused
