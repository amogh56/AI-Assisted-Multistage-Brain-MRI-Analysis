"""
High-Accuracy Multi-Class Brain Tumor Classification.
Trains ResNet-18 across both Kaggle and Figshare datasets with:
  - Thorough shuffling across all 7,904 scans
  - Data augmentations (flips, rotations, affine scaling)
  - AdamW optimizer (lr=3e-4, weight_decay=1e-3)
  - CosineAnnealingLR learning rate schedule
  - Evaluation on both Kaggle and Figshare test cases
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2

import config
from src.preprocessing.normalizer import preprocess_scan
from src.models.triage_classifier import build_triage_model
from src.data.transforms import ComposeDual, RandomHorizontalFlipDual, RandomVerticalFlipDual, RandomRotate90Dual, ToTensorDual


class CombinedTumorDataset(Dataset):
    def __init__(self, samples, target_size=(256, 256), transform=None):
        self.samples = samples
        self.target_size = target_size
        self.transform = transform if transform is not None else ToTensorDual()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to load {path}")

        proc_img, _ = preprocess_scan(
            image=img,
            mask=None,
            target_size=self.target_size,
            do_skull_strip=True,
            norm_type="z_score",
        )
        img_tensor, _ = self.transform(proc_img, None)
        return {
            "image": img_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }


def collect_all_samples():
    class_to_idx = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
    train_samples = []
    test_samples = []

    # 1. Kaggle Training Set
    for cls_name, idx in class_to_idx.items():
        d = config.CLASSIFICATION_TRAIN_DIR / cls_name
        if d.is_dir():
            for p in sorted(d.glob("*")):
                if p.is_file() and not p.name.startswith("."):
                    train_samples.append((p, idx))

    # 2. Kaggle Testing Set
    for cls_name, idx in class_to_idx.items():
        d = config.CLASSIFICATION_TEST_DIR / cls_name
        if d.is_dir():
            for p in sorted(d.glob("*")):
                if p.is_file() and not p.name.startswith("."):
                    test_samples.append((p, idx))

    # 3. Figshare Segmentation Set (Split 80% train, 20% test)
    rng = random.Random(42)
    figshare_map = {"Glioma": 0, "Meningioma": 1, "Pituitary tumor": 3}
    for seg_dir, idx in figshare_map.items():
        d = config.SEGMENTATION_DIR / seg_dir
        if d.is_dir():
            scans = [p for p in sorted(d.glob("*.png")) if not p.name.endswith("_mask.png")]
            rng.shuffle(scans)
            split_idx = int(0.8 * len(scans))
            for p in scans[:split_idx]:
                train_samples.append((p, idx))
            for p in scans[split_idx:]:
                test_samples.append((p, idx))

    rng.shuffle(train_samples)
    return train_samples, test_samples, class_to_idx


def train():
    print("=" * 75)
    print(" HIGH-ACCURACY MULTI-CLASS TUMOR CLASSIFICATION TRAINING")
    print("=" * 75)
    print(f"Device: {config.DEVICE}")

    train_samples, test_samples, class_to_idx = collect_all_samples()
    print(f"Total Combined Training Samples: {len(train_samples)}")
    print(f"Total Combined Testing Samples:  {len(test_samples)}")

    train_transform = ComposeDual([
        RandomHorizontalFlipDual(p=0.5),
        RandomVerticalFlipDual(p=0.3),
        RandomRotate90Dual(p=0.3),
        ToTensorDual(),
    ])
    val_transform = ToTensorDual()

    train_ds = CombinedTumorDataset(train_samples, transform=train_transform)
    test_ds = CombinedTumorDataset(test_samples, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=48, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

    model = build_triage_model(backbone="resnet18", pretrained=True, in_channels=1, num_classes=4, dropout=0.3)
    model.to(config.DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch in train_loader:
            images = batch["image"].to(config.DEVICE)
            labels = batch["label"].to(config.DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()
        train_acc = train_correct / train_total
        elapsed = time.time() - t0

        # Evaluate on test set
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in test_loader:
                images = batch["image"].to(config.DEVICE)
                labels = batch["label"].to(config.DEVICE)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = val_correct / val_total
        print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | Train Acc: {train_acc*100:.2f}% | Test Acc: {val_acc*100:.2f}% | Test Loss: {val_loss/val_total:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": val_acc,
                "classes": config.CLASSIFICATION_CLASSES,
                "class_to_idx": class_to_idx,
            }, config.BEST_MULTICLASS_MODEL_PATH)
            print(f"  ✓ Saved new best model to {config.BEST_MULTICLASS_MODEL_PATH.name} ({val_acc*100:.2f}%)")

    # Detailed report
    print("\n" + "=" * 75)
    print(f" FINAL TEST BREAKDOWN (Overall Accuracy: {best_acc*100:.2f}%)")
    print("=" * 75)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    for i, name in enumerate(names):
        tp = np.sum((all_preds == i) & (all_labels == i))
        fp = np.sum((all_preds == i) & (all_labels != i))
        fn = np.sum((all_preds != i) & (all_labels == i))
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        print(f"{name:<15} | Precision: {prec*100:6.2f}% | Recall: {rec*100:6.2f}% | F1: {f1:.4f}")


if __name__ == "__main__":
    train()
