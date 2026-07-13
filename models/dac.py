"""DACModel: end-to-end assembly of the DAC framework.

Wires together:
  - CNN branch  (local, EfficientNet-B3 default)
  - ViT branch  (global, DINOv2-small default)
  - CGCG gate   (per-sample reliability weights)
  - APC head    (prototype-based calibrated classification)

Forward returns everything the loss functions need: class probabilities,
gate weights r, and the per-branch probability distributions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .branches import build_cnn_branch, build_vit_branch, EMBED_DIMS
from .gate import CrossGranularityCalibrationGate
from .classifier import AdaptivePrototypeClassifier


class DACModel(nn.Module):
    """Full DAC model (Algorithm 1 in the paper).

    Args:
        num_classes:    K — number of diagnostic categories.
        cnn_backbone:   timm name for the CNN branch.
        vit_backbone:   timm name for the ViT branch.
        pretrained:     load ImageNet / DINO pre-trained weights.
        prototype_dim:  projection dimension inside APC.
        ema_momentum:   EMA momentum m (paper: 0.99).
        img_size:       input resolution (224 for all paper experiments).
    """

    def __init__(
        self,
        num_classes: int,
        cnn_backbone: str = "efficientnet_b3",
        vit_backbone: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        prototype_dim: int = 512,
        ema_momentum: float = 0.99,
        img_size: int = 224,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ---- branches --------------------------------------------------
        self.cnn_branch = build_cnn_branch(num_classes, cnn_backbone, pretrained)
        self.vit_branch = build_vit_branch(num_classes, vit_backbone, pretrained, img_size)

        d_L = EMBED_DIMS[cnn_backbone]
        d_G = EMBED_DIMS[vit_backbone]

        # ---- CGCG gate -------------------------------------------------
        self.gate = CrossGranularityCalibrationGate(d_L, d_G, ema_momentum)

        # ---- APC head --------------------------------------------------
        self.apc = AdaptivePrototypeClassifier(
            in_dim=d_L + d_G,
            num_classes=num_classes,
            embed_dim=prototype_dim,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full forward pass.

        Args:
            x: (B, 3, H, W) input images, normalised to ImageNet stats.

        Returns dict with keys:
            "probs"     (B, K)  final APC calibrated confidence scores
            "logits"    (B, K)  final APC raw logits (for L_CE)
            "prob_cnn"  (B, K)  CNN branch softmax probs (for L_rel / entropy)
            "prob_vit"  (B, K)  ViT branch softmax probs
            "r"         (B, 2)  gate fusion weights [r_L, r_G]
            "rho"       (B, 5)  reliability cue vector [H_L, H_G, D, C_L, C_G]
        """
        # ---- per-branch predictions ------------------------------------
        logits_cnn, embed_cnn = self.cnn_branch(x)
        logits_vit, embed_vit = self.vit_branch(x)

        prob_cnn = F.softmax(logits_cnn, dim=-1)
        prob_vit = F.softmax(logits_vit, dim=-1)

        # ---- gate ------------------------------------------------------
        r, rho, fused = self.gate(prob_cnn, prob_vit, embed_cnn, embed_vit)

        # ---- APC -------------------------------------------------------
        probs, logits = self.apc(fused)

        return {
            "probs":    probs,
            "logits":   logits,
            "prob_cnn": prob_cnn,
            "prob_vit": prob_vit,
            "r":        r,
            "rho":      rho,
        }

    def get_branch_embeddings(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (embed_cnn, embed_vit) without full forward — used for
        warm-starting APC prototypes before training begins."""
        with torch.no_grad():
            _, embed_cnn = self.cnn_branch(x)
            _, embed_vit = self.vit_branch(x)
        fused = torch.cat([embed_cnn, embed_vit], dim=1)
        return fused
