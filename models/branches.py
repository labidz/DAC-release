"""CNN and Transformer branch constructors.

Each branch returns (logits, embedding):
  - logits:    (B, K)  unnormalized class scores
  - embedding: (B, d)  penultimate-layer feature vector

Backbone choices for the three DAC configurations (Table 4 in the paper):
  DAC-A : EfficientNet-B3 + DINOv2-small   [primary]
  DAC-B : ConvNeXt-V2-Tiny + ViT-B/16
  DAC-C : MaxViT-T + Swin-B
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm


# ---------------------------------------------------------------------------
# Internal wrapper so every branch exposes the same (logits, embed) API
# ---------------------------------------------------------------------------

class _BranchWrapper(nn.Module):
    """Thin wrapper around a timm backbone that:
      1. removes the original classification head,
      2. attaches a fresh linear head for K classes,
      3. exposes both embedding and logits in one forward pass.
    """

    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone       # head already replaced / stripped
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor):
        embed = self.backbone(x)       # (B, embed_dim)
        logits = self.head(embed)      # (B, K)
        return logits, embed


# ---------------------------------------------------------------------------
# Public constructors
# ---------------------------------------------------------------------------

def build_cnn_branch(
    num_classes: int,
    backbone_name: str = "efficientnet_b3",
    pretrained: bool = True,
) -> _BranchWrapper:
    """Construct the local (CNN) branch.

    Args:
        num_classes:   number of target classes (7 for HAM10000, 4 for OCT).
        backbone_name: timm model name.  Supported:
                       "efficientnet_b3"       (DAC-A, d_L = 1536)
                       "convnextv2_tiny"        (DAC-B, d_L = 768)
                       "maxvit_tiny_tf_224"     (DAC-C, d_L = 512)
        pretrained:    load ImageNet-1k weights.
    """
    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        num_classes=0,   # strip classifier head; returns embedding
        global_pool="avg",
    )
    embed_dim = backbone.num_features
    return _BranchWrapper(backbone, embed_dim, num_classes)


def build_vit_branch(
    num_classes: int,
    backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
    pretrained: bool = True,
    img_size: int = 224,
) -> _BranchWrapper:
    """Construct the global (Transformer) branch.

    Args:
        num_classes:   number of target classes.
        backbone_name: timm model name.  Supported:
                       "vit_small_patch14_dinov2.lvd142m" (DAC-A, d_G = 384)
                       "vit_base_patch16_224.orig_in21k"  (DAC-B, d_G = 768)
                       "swin_base_patch4_window7_224"      (DAC-C, d_G = 1024)
        pretrained:    load DINO / supervised pre-trained weights.
        img_size:      input resolution; must match backbone expectation.
    """
    # DINOv2 ViT-S uses 14×14 patches → 224/14 = 16 tokens per side → fine.
    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",
        img_size=img_size,
    )
    embed_dim = backbone.num_features
    return _BranchWrapper(backbone, embed_dim, num_classes)


# ---------------------------------------------------------------------------
# Convenience: backbone-name → embed_dim lookup (used by gate / APC)
# ---------------------------------------------------------------------------

EMBED_DIMS: dict[str, int] = {
    # CNN branches
    "efficientnet_b3": 1536,
    "convnextv2_tiny": 768,
    "maxvit_tiny_tf_224": 512,
    # ViT branches
    "vit_small_patch14_dinov2.lvd142m": 384,
    "vit_base_patch16_224.orig_in21k": 768,
    "swin_base_patch4_window7_224": 1024,
}
