"""Multi-channel DeepLabV3+ architecture and Dice+BCE loss for glacier boundary segmentation."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_deeplabv3plus(
    in_channels: int = 12,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = None,
    classes: int = 1,
) -> nn.Module:
    """Create a PyTorch DeepLabV3+ model supporting multi-sensor (S2 + S1 + DEM) input tensors."""
    return smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )


class DiceBCELoss(nn.Module):
    """Combined Soft Dice + Binary Cross-Entropy loss for class-imbalanced glacier masks."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def compute_binary_metrics(
    probs: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute pixel-level IoU, Dice/F1, Precision, and Recall."""
    if isinstance(probs, torch.Tensor):
        pred = (probs.detach().cpu().numpy() >= threshold).astype(bool)
    else:
        pred = (probs >= threshold).astype(bool)

    if isinstance(targets, torch.Tensor):
        gt = (targets.detach().cpu().numpy() >= 0.5).astype(bool)
    else:
        gt = (targets >= 0.5).astype(bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }


import numpy as np  # noqa: E402
