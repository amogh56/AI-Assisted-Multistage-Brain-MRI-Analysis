"""
Universal Multi-Class Brain Tumor Classifier Training Script.
Trained on ALL available MRI scans (7,904 total) across both Kaggle and Figshare datasets:
  - Kaggle Training: 1,321 Glioma, 1,339 Meningioma, 1,457 Pituitary, 1,595 No Tumor
  - Figshare Clinical: 554 Glioma, 708 Meningioma, 930 Pituitary
Uses whole-head imaging (do_skull_strip=False) to preserve all dura, calvarium, and tumor borders.
Pre-caches into RAM for high-throughput Apple Silicon MPS training.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config
from src.preprocessing.normalizer import preprocess_scan
from src.models.triage_classifier import build_triage_model


class UniversalMRIDataset(Dataset):
    """In-memory dataset for 7,900+ scans with fast random access."""
    def __init__(self, images, labels, is_train=True):
        self.images = images
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].copy()
        label = self.labels[idx]

        if self.is_train:
            if random.random() > 0.5:
                img = np.fliplr(img).copy()

        tensor = torch.from_numpy(img).unsqueeze(0).float()
        return tensor, label


def collect_all_samples():
    """Collect all 7,904 scans across Kaggle and Figshare."""
    class_map = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
    samples = []

    # 1. Kaggle Training Scans
    for cls_name, idx in class_map.items():
        d = config.CLASSIFICATION_TRAIN_DIR / cls_name
        if d.is_dir():
            for p in sorted(d.glob("*")):
                if p.is_file() and not p.name.startswith("."):
                    samples.append((p, idx))

    # 2. Figshare Clinical Scans
    fig_map = {"Glioma": 0, "Meningioma": 1, "Pituitary tumor": 3}
    for folder, idx in fig_map.items():
        d = config.SEGMENTATION_DIR / folder
        if d.is_dir():
            for p in sorted(d.glob("*.png")):
                if not p.name.endswith("_mask.png"):
                    samples.append((p, idx))

    print(f"Total Combined MRI Scans: {len(samples)}")
    return samples


def main():
    print("=" * 75)
    print(" UNIVERSAL MULTI-CLASS BRAIN TUMOR CLASSIFIER (7,904 SCANS)")
    print("=" * 75)
    print("Device:", config.DEVICE)
    print("Classes:", config.CLASSIFICATION_CLASSES)

    all_samples = collect_all_samples()

    # Pre-cache whole-head scans in RAM
    print("\nPre-caching scans into memory (do_skull_strip=False)...")
    t0_cache = time.time()
    images = []
    labels = []

    for path, lbl in all_samples:
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        proc, _ = preprocess_scan(
            image=raw,
            mask=None,
            target_size=config.DEFAULT_IMAGE_SIZE,
            do_skull_strip=False,  # Whole-head preservation
            norm_type="z_score",
        )
        images.append(proc)
        labels.append(lbl)

    images = np.stack(images, axis=0)  # (N, 256, 256)
    labels = np.array(labels, dtype=np.int64)
    print(f"Pre-cached {len(images)} scans in {time.time() - t0_cache:.1f}s!")

    # Train / Val Split (85% / 15%)
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(images))
    images = images[perm]
    labels = labels[perm]

    split = int(0.85 * len(images))
    train_x, train_y = images[:split], labels[:split]
    val_x, val_y = images[split:], labels[split:]
    print(f"Train set: {len(train_x)} | Validation set: {len(val_x)}")

    train_ds = UniversalMRIDataset(train_x, train_y, is_train=True)
    val_ds = UniversalMRIDataset(val_x, val_y, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = build_triage_model(backbone="resnet18", pretrained=True, in_channels=1, num_classes=4, dropout=0.2)
    model.to(config.DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    print(f"\nTraining for {epochs} Epochs on {config.DEVICE}...")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_cor, train_tot = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_cor += (logits.argmax(1) == y).sum().item()
            train_tot += y.size(0)

        scheduler.step()

        # Validation
        model.eval()
        val_loss, val_cor, val_tot = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                val_cor += (logits.argmax(1) == y).sum().item()
                val_tot += y.size(0)

        train_acc = train_cor / train_tot
        val_acc = val_cor / val_tot
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": val_acc,
                "classes": config.CLASSIFICATION_CLASSES,
                "class_to_idx": {c: i for i, c in enumerate(config.CLASSIFICATION_CLASSES)},
            }, config.BEST_MULTICLASS_MODEL_PATH)
            print(f"  ✓ Saved checkpoint to {config.BEST_MULTICLASS_MODEL_PATH.name} ({val_acc*100:.2f}%)")

    # Benchmarking on both Figshare and Kaggle Scans
    print("\n" + "=" * 75)
    print(" VERIFYING ON BOTH FIGSHARE AND KAGGLE BENCHMARKS")
    print("=" * 75)
    ckpt = torch.load(config.BEST_MULTICLASS_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    test_cases = [
        # Figshare Clinical Scans
        ("Figshare Glioma (enh_2057.png)", config.SEGMENTATION_DIR / "Glioma/enh_2057.png", "Glioma"),
        ("Figshare Meningioma (enh_610.png)", config.SEGMENTATION_DIR / "Meningioma/enh_610.png", "Meningioma"),
        ("Figshare Pituitary (enh_1204.png)", config.SEGMENTATION_DIR / "Pituitary tumor/enh_1204.png", "Pituitary"),
        # Kaggle Testing Scans
        ("Kaggle Glioma (enh_Te-glTr_0000.jpg)", config.CLASSIFICATION_TEST_DIR / "glioma/enh_Te-glTr_0000.jpg", "Glioma"),
        ("Kaggle Meningioma (enh_Te-meTr_0000.jpg)", config.CLASSIFICATION_TEST_DIR / "meningioma/enh_Te-meTr_0000.jpg", "Meningioma"),
        ("Kaggle Pituitary (enh_Te-piTr_0000.jpg)", config.CLASSIFICATION_TEST_DIR / "pituitary/enh_Te-piTr_0000.jpg", "Pituitary"),
        ("Kaggle No Tumor (enh_Te-noTr_0000.jpg)", config.CLASSIFICATION_TEST_DIR / "notumor/enh_Te-noTr_0000.jpg", "No Tumor"),
    ]

    for desc, path, expected in test_cases:
        if not path.is_file():
            print(f"Skipping {desc} (file not found)")
            continue
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        proc, _ = preprocess_scan(raw, None, config.DEFAULT_IMAGE_SIZE, False, "z_score")
        t = torch.from_numpy(proc).unsqueeze(0).unsqueeze(0).float().to(config.DEVICE)
        with torch.no_grad():
            p = model.predict_proba(t)[0].cpu().numpy()
        pred_idx = p.argmax()
        pred_name = names[pred_idx]
        correct = (pred_name.lower() == expected.lower())
        mark = "✓ PASSED" if correct else "✗ FAILED"
        probs_str = ", ".join([f"{names[i]}: {p[i]*100:.1f}%" for i in range(4)])
        print(f"{mark} | {desc:<40} -> Pred: {pred_name:<10} | Probs: [{probs_str}]")


if __name__ == "__main__":
    main()
