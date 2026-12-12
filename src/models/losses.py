"""
Loss Functions and Evaluation Metrics for Medical Image Segmentation.
Implements:
  1. Dice Loss (handles severe foreground/background class imbalance).
  2. Hybrid Dice-BCE Loss (combines spatial boundary accuracy with smooth probabilistic gradients).
  3. Dice Similarity Coefficient (DSC) evaluation metric.
  4. Intersection over Union (IoU / Jaccard index) evaluation metric.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.
    Computes: 1 - (2 * |P * G| + eps) / (|P| + |G| + eps)
    where P = sigmoid(logits) and G = ground truth {0, 1}.
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Flatten spatial dimensions (B, -1)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = torch.sum(probs_flat * targets_flat, dim=1)
        total = torch.sum(probs_flat, dim=1) + torch.sum(targets_flat, dim=1)

        dice = (2.0 * intersection + self.smooth) / (total + self.smooth)
        return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """
    Hybrid Dice + Binary Cross-Entropy (BCE) Loss.
    Loss = alpha * DiceLoss + beta * BCEWithLogitsLoss.
    Addresses extreme class imbalance while maintaining calibrated probabilities.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.dice = DiceLoss(smooth=smooth)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_dice = self.dice(logits, targets)
        loss_bce = self.bce(logits, targets)
        return self.alpha * loss_dice + self.beta * loss_bce


def compute_dice_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute binary Dice Similarity Coefficient (DSC) metric on thresholded predictions.
    
    Args:
        logits: Raw network output logits.
        targets: Ground truth binary masks {0.0, 1.0}.
        threshold: Decision threshold for sigmoid probabilities.
        epsilon: Stability term to avoid division by zero.
        
    Returns:
        DSC score as float in [0.0, 1.0].
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        preds_flat = preds.view(preds.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = torch.sum(preds_flat * targets_flat, dim=1)
        cardinality = torch.sum(preds_flat, dim=1) + torch.sum(targets_flat, dim=1)

        # In cases where both prediction and ground truth are empty (no tumor), DSC = 1.0
        both_empty = (cardinality == 0)
        dice = (2.0 * intersection + epsilon) / (cardinality + epsilon)
        dice = torch.where(both_empty, torch.ones_like(dice), dice)

        return float(dice.mean().item())


def compute_iou_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard Index).
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        preds_flat = preds.view(preds.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = torch.sum(preds_flat * targets_flat, dim=1)
        union = torch.sum(preds_flat, dim=1) + torch.sum(targets_flat, dim=1) - intersection

        both_empty = (union == 0)
        iou = (intersection + epsilon) / (union + epsilon)
        iou = torch.where(both_empty, torch.ones_like(iou), iou)

        return float(iou.mean().item())
