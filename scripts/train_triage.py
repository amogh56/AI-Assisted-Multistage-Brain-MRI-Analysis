#!/usr/bin/env python3
"""
Phase 3: Stage 1 — Tumor Detection & Triage Model Training Script.
Trains a lightweight binary classifier (ResNet18 or MobileNetV2) to classify:
  0 = No Tumor
  1 = Tumor Present
Evaluates Accuracy, Precision, Recall, and F1-score on held-out validation set.
Saves best model checkpoint to checkpoints/best_triage_model.pth.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import matplotlib.pyplot as plt

import config
from src.models.triage_classifier import build_triage_model
from src.data.dataset import create_triage_dataloaders
from src.training.triage_trainer import train_triage_model, evaluate_triage


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 1 Tumor Triage Classifier")
    parser.add_argument("--backbone", type=str, default=config.TRIAGE_BACKBONE, choices=["resnet18", "mobilenet_v2"])
    parser.add_argument("--epochs", type=int, default=config.TRIAGE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRIAGE_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.TRIAGE_LR)
    parser.add_argument("--limit-samples", type=int, default=None, help="Optionally limit dataset for rapid testing")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(" PHASE 3: STAGE 1 — TUMOR DETECTION & TRIAGE MODEL")
    print(f" Backbone: {args.backbone.upper()} | Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f" Device: {config.DEVICE}")
    print("=" * 70)

    # 1. Create DataLoaders
    print("\n[1] Preparing Binary Triage DataLoaders from DATASET/classification...")
    train_loader, val_loader = create_triage_dataloaders(
        train_dir=config.CLASSIFICATION_TRAIN_DIR,
        val_dir=config.CLASSIFICATION_TEST_DIR,  # Held-out testing directory
        batch_size=args.batch_size,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=False,  # Classification scans are whole head slices
        norm_type="z_score",
        as_grayscale=True,
        num_workers=0,
    )
    print(f"  * Train dataset: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"  * Held-out Val/Test dataset: {len(val_loader.dataset)} samples ({len(val_loader)} batches)")

    # 2. Build Backbone
    print(f"\n[2] Building {args.backbone.upper()} binary classification backbone...")
    model = build_triage_model(
        backbone=args.backbone,
        pretrained=True,
        in_channels=1,
        dropout=0.3,
    )

    # 3. Train Model
    print("\n[3] Training Classifier with BCEWithLogitsLoss and Adam...")
    results = train_triage_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=config.DEVICE,
        checkpoint_path=str(config.BEST_TRIAGE_MODEL_PATH),
    )

    best_metrics = results["best_metrics"]
    history = results["history"]

    # 4. Final Evaluation & Report
    print("\n" + "=" * 70)
    print(" STAGE 1 TRIAGE MODEL FINAL PERFORMANCE REPORT")
    print("=" * 70)
    print(f"  Accuracy:  {best_metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  Recall:    {best_metrics['recall']:.4f}")
    print(f"  F1-Score:  {best_metrics['f1']:.4f}")
    cm = best_metrics["confusion_matrix"]
    print("  Confusion Matrix:")
    print(f"    True Positives  (Tumor detected):   {cm['TP']:4d}")
    print(f"    False Positives (False alarms):     {cm['FP']:4d}")
    print(f"    True Negatives  (Healthy cleared):  {cm['TN']:4d}")
    print(f"    False Negatives (Missed tumors):    {cm['FN']:4d}")

    # 5. Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(range(1, args.epochs + 1), history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(range(1, args.epochs + 1), history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title(f"Triage Loss ({args.backbone.upper()})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(range(1, args.epochs + 1), [a * 100 for a in history["val_acc"]], label="Val Accuracy", marker="o", color="green")
    axes[1].plot(range(1, args.epochs + 1), [f * 100 for f in history["val_f1"]], label="Val F1-Score", marker="^", color="purple")
    axes[1].set_title("Validation Metrics (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    curve_path = config.OUTPUT_DIR / "triage_training_curves.png"
    plt.savefig(curve_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved training curves figure to: {curve_path}]")
    print(f"[Best checkpoint saved to: {config.BEST_TRIAGE_MODEL_PATH}]")


if __name__ == "__main__":
    main()
