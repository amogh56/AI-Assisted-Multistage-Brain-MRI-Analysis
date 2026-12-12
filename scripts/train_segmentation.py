#!/usr/bin/env python3
"""
Phase 4: Stage 2 — Precision Segmentation (U-Net) Training Script.
Trains 2D U-Net using combined Dice + Binary Cross-Entropy (BCE) Loss.
Tracks Dice Similarity Coefficient (DSC) and saves best_model.pth.
Generates visual prediction overlays in outputs/segmentation_predictions.png.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt

import config
from src.models.unet import build_segmentation_model
from src.models.losses import DiceBCELoss, compute_dice_score, compute_iou_score
from src.data.dataset import create_segmentation_dataloaders
from src.training.segmentation_trainer import train_segmentation_model, evaluate_segmentation


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 2 Precision Segmentation (U-Net)")
    parser.add_argument("--model", type=str, default=config.SEG_MODEL_NAME, choices=["unet", "monai_unet"])
    parser.add_argument("--epochs", type=int, default=config.SEG_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.SEG_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.SEG_LR)
    return parser.parse_args()


def plot_predictions(
    model: torch.nn.Module,
    test_loader,
    device: torch.device,
    output_path: Path,
    num_samples: int = 4,
):
    """Plot sample test predictions comparing Raw Scan, Ground Truth, and Predicted Mask."""
    model.eval()
    batch = next(iter(test_loader))
    images = batch["image"].to(device)
    masks = batch["mask"].to(device)
    classes = batch["class_name"]

    with torch.no_grad():
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    for i in range(num_samples):
        img_np = images[i, 0].cpu().numpy()
        mask_np = masks[i, 0].cpu().numpy()
        pred_np = preds[i, 0].cpu().numpy()
        cls_name = classes[i]

        sample_dice = compute_dice_score(logits[i:i+1], masks[i:i+1])
        sample_iou = compute_iou_score(logits[i:i+1], masks[i:i+1])

        # 1. Preprocessed Scan
        axes[i, 0].imshow(img_np, cmap="bone")
        axes[i, 0].set_title(f"MRI Scan ({cls_name})\nSlice #{i+1}")
        axes[i, 0].axis("off")

        # 2. Ground Truth Mask
        axes[i, 1].imshow(mask_np, cmap="gray")
        axes[i, 1].set_title(f"Ground Truth Mask\nArea: {int(mask_np.sum())} px")
        axes[i, 1].axis("off")

        # 3. Predicted Mask
        axes[i, 2].imshow(pred_np, cmap="gray")
        axes[i, 2].set_title(f"U-Net Predicted Mask\nDSC: {sample_dice:.3f} | IoU: {sample_iou:.3f}")
        axes[i, 2].axis("off")

        # 4. Predicted Overlay
        norm_img = ((img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8) * 255).astype(np.uint8)
        overlay = plt.cm.bone(norm_img)[:, :, :3].copy()
        # Green for True Positives / Ground Truth
        overlay[mask_np > 0.5] = [0.2, 0.8, 0.2]
        # Red for Prediction
        overlay[pred_np > 0.5] = [1.0, 0.2, 0.2]
        # Yellow for Intersection
        overlay[(mask_np > 0.5) & (pred_np > 0.5)] = [1.0, 0.9, 0.1]

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Overlay (Yellow: Overlap)")
        axes[i, 3].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()
    print("=" * 70)
    print(" PHASE 4: STAGE 2 — PRECISION SEGMENTATION (U-NET)")
    print(f" Model: {args.model.upper()} | Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f" Device: {config.DEVICE}")
    print("=" * 70)

    # 1. Create DataLoaders
    print("\n[1] Preparing Segmentation DataLoaders from DATASET/Segmentation...")
    train_loader, val_loader, test_loader = create_segmentation_dataloaders(
        root_dir=config.SEGMENTATION_DIR,
        batch_size=args.batch_size,
        val_split=0.15,
        test_split=0.10,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=True,
        norm_type="z_score",
        as_grayscale=True,
        num_workers=0,
    )
    print(f"  * Train set: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"  * Val set:   {len(val_loader.dataset)} samples ({len(val_loader)} batches)")
    print(f"  * Test set:  {len(test_loader.dataset)} samples ({len(test_loader)} batches)")

    # 2. Build Model
    print(f"\n[2] Instantiating 2D {args.model.upper()} architecture...")
    model = build_segmentation_model(
        model_name=args.model,
        in_channels=1,
        out_channels=1,
        base_features=32,
    )

    # 3. Train Model
    print("\n[3] Training U-Net with hybrid Dice-BCE loss and Adam...")
    results = train_segmentation_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=config.DEVICE,
        checkpoint_path=str(config.BEST_SEGMENTATION_MODEL_PATH),
    )

    best_metrics = results["best_metrics"]
    history = results["history"]

    # 4. Evaluate on Test Set
    print("\n" + "=" * 70)
    print(" STAGE 2 U-NET SEGMENTATION EVALUATION (TEST SET)")
    print("=" * 70)
    test_metrics = evaluate_segmentation(
        model=model,
        dataloader=test_loader,
        criterion=DiceBCELoss(),
        device=config.DEVICE,
    )
    print(f"  Test Loss:                            {test_metrics['loss']:.4f}")
    print(f"  Test Dice Similarity Coefficient (DSC):{test_metrics['dice']:.4f}")
    print(f"  Test Intersection over Union (IoU):   {test_metrics['iou']:.4f}")
    print(f"  Best Validation DSC:                  {best_metrics['dice']:.4f}")

    # 5. Visual Predictions Plot
    out_pred_path = config.OUTPUT_DIR / "segmentation_predictions.png"
    plot_predictions(
        model=model,
        test_loader=test_loader,
        device=config.DEVICE,
        output_path=out_pred_path,
        num_samples=4,
    )
    print(f"\n[Saved segmentation prediction overlays to: {out_pred_path}]")
    print(f"[Best checkpoint saved to: {config.BEST_SEGMENTATION_MODEL_PATH}]")


if __name__ == "__main__":
    main()
