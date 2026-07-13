"""Adaptive Prototype Classifier (APC).

Implements Sec. 3.4 of the DAC paper:
  - Maintains K trainable prototype vectors mu_k ∈ R^d (Eq. 11).
  - Classification via minimum calibrated cosine distance.
  - Confidence scores derived from softmax over negative distances.

Distance-based classification naturally prevents extreme confidence
values because predictions are bounded by the distribution of
feature-to-prototype distances, unlike linear classifiers where logit
magnitudes can grow arbitrarily during training (paper, Sec. 3.4).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptivePrototypeClassifier(nn.Module):
    """Prototype-based classification head for the fused embedding.

    Args:
        in_dim:      dimensionality of the fused embedding (d_L + d_G
                     for the default concat fusion in Eq. 10, or d after
                     a projection layer if embed_dim is provided).
        num_classes: K (7 for HAM10000, 4 for OCT).
        embed_dim:   if provided, a linear projection is applied first
                     to map in_dim -> embed_dim before prototype matching.
                     Useful when d_L + d_G is very large (e.g. 1920 for
                     EfficientNet-B3 + DINOv2-small).
        temperature: scaling factor applied to cosine distances before
                     softmax; initialized to 1.0, left fixed (paper
                     does not learn temperature separately from prototypes).
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        temperature: float = 10.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature

        # Optional projection to a shared prototype space
        self.proj = (
            nn.Linear(in_dim, embed_dim, bias=False)
            if in_dim != embed_dim
            else nn.Identity()
        )
        actual_dim = embed_dim if in_dim != embed_dim else in_dim

        # Learnable prototype matrix mu ∈ R^{K × d}
        self.prototypes = nn.Parameter(
            torch.empty(num_classes, actual_dim)
        )
        nn.init.kaiming_uniform_(self.prototypes, a=math.sqrt(5))

    def forward(self, fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute class probabilities via prototype cosine distance.

        Args:
            fused: (B, in_dim) fused embedding from the gate.

        Returns:
            probs:  (B, K) calibrated confidence scores (softmax over
                    negative cosine distances × temperature).
            logits: (B, K) raw scores before softmax (for cross-entropy).
        """
        z = self.proj(fused)                              # (B, d)
        z_norm = F.normalize(z, p=2, dim=1)              # (B, d)
        p_norm = F.normalize(self.prototypes, p=2, dim=1) # (K, d)

        # cosine similarity ∈ [-1, 1]; higher = closer to prototype
        cos_sim = z_norm @ p_norm.T                       # (B, K)

        # Convert to "confidence logits": higher similarity → higher score
        logits = self.temperature * cos_sim               # (B, K)
        probs  = F.softmax(logits, dim=-1)                # (B, K)

        return probs, logits

    @torch.no_grad()
    def init_prototypes_from_embeddings(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Warm-start prototypes as class-mean embeddings.

        Called once before training begins to avoid the cold-start
        problem where prototypes are uniformly uninformative in epoch 1.

        Args:
            embeddings: (N, in_dim) full training-set embeddings.
            labels:     (N,) integer class labels.
        """
        z = self.proj(embeddings)
        z_norm = F.normalize(z, p=2, dim=1)
        for k in range(self.num_classes):
            mask = labels == k
            if mask.sum() > 0:
                self.prototypes.data[k] = z_norm[mask].mean(dim=0)
