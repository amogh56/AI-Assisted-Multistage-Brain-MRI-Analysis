"""
Training and Validation Engine for Stage 2 Precision Segmentation (U-Net).
Trains on image-mask pairs using combined Dice-BCE loss, computes Dice Similarity
Coefficient (DSC) and IoU, and saves best_model.pth.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.losses import DiceBCELoss, compute_dice_score, compute_iou_score


def train_one_epoch_segmentation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train U-Net for one epoch, returning average batch loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for batch in dataloader:
        images = batch["image"].to(device)  # (B, 1, H, W)
        masks = batch["mask"].to(device)    # (B, 1, H, W)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    return running_loss / total_samples if total_samples > 0 else 0.0


@torch.no_grad()
def evaluate_segmentation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate U-Net on validation/test set.
    Computes Loss, Dice Similarity Coefficient (DSC), and IoU.
    """
    model.eval()
    running_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_dice += compute_dice_score(logits, masks) * batch_size
        total_iou += compute_iou_score(logits, masks) * batch_size
        total_samples += batch_size

    mean_loss = running_loss / total_samples if total_samples > 0 else 0.0
    mean_dice = total_dice / total_samples if total_samples > 0 else 0.0
    mean_iou = total_iou / total_samples if total_samples > 0 else 0.0

    return {
        "loss": mean_loss,
        "dice": mean_dice,
        "iou": mean_iou,
    }


def train_segmentation_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full training routine for U-Net Precision Segmentation.
    Saves best_model.pth based on validation Dice score.
    """
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = model.to(device)
    criterion = DiceBCELoss(alpha=0.5, beta=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
    }

    best_dice = -1.0
    best_metrics = {}

    print(f"Starting U-Net Segmentation Training on device: {device} | Epochs: {epochs}")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch_segmentation(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = evaluate_segmentation(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"DSC: {val_metrics['dice']:.4f} "
            f"IoU: {val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            best_metrics = val_metrics
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": val_metrics,
                }, checkpoint_path)
                print(f"  -> Saved new best model checkpoint (DSC: {best_dice:.4f}) to {checkpoint_path}")

    return {
        "history": history,
        "best_metrics": best_metrics,
    }
