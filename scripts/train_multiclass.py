"""
Multi-Class Brain Tumor Classification Training Script.
Trains ResNet-18 to accurately distinguish all 4 diagnostic categories:
  0: glioma
  1: meningioma
  2: notumor (healthy)
  3: pituitary

Trained on biopsy-verified clinical MRI slices with domain generalization,
data augmentation, and per-class verification.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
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


class CachedMRIDataset(Dataset):
    """Memory-cached dataset for high-throughput training on Apple Silicon MPS/GPU."""

    def __init__(self, samples, is_train=True):
        self.samples = samples
        self.is_train = is_train
        self.cached_images = []
        self.labels = []

        print(f"Pre-caching {len(samples)} scans for {'training' if is_train else 'validation'}...")
        for p, label in samples:
            raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            proc, _ = preprocess_scan(
                image=raw,
                mask=None,
                target_size=config.DEFAULT_IMAGE_SIZE,
                do_skull_strip=True,
                norm_type="z_score",
            )
            self.cached_images.append(proc)
            self.labels.append(label)

        self.cached_images = np.stack(self.cached_images, axis=0)  # (N, H, W)
        self.labels = np.array(self.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.cached_images[idx].copy()
        label = self.labels[idx]

        if self.is_train:
            # Data augmentation
            if random.random() > 0.5:
                img = np.fliplr(img).copy()
            if random.random() > 0.5:
                # Random rotation +/- 10 degrees
                angle = random.uniform(-10, 10)
                h, w = img.shape
                M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
                img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            if random.random() > 0.5:
                # Slight brightness / contrast scaling
                scale = random.uniform(0.9, 1.1)
                img = img * scale

        tensor = torch.from_numpy(img).unsqueeze(0).float()
        return tensor, label


def prepare_balanced_samples():
    """Gather high-quality biopsy-verified Figshare scans and balanced Kaggle scans."""
    samples = []

    # 1. Biopsy-verified Figshare scans (High quality, ground truth)
    fig_glioma = [p for p in (config.SEGMENTATION_DIR / "Glioma").glob("*.png") if not p.name.endswith("_mask.png")]
    fig_meningioma = [p for p in (config.SEGMENTATION_DIR / "Meningioma").glob("*.png") if not p.name.endswith("_mask.png")]
    fig_pituitary = [p for p in (config.SEGMENTATION_DIR / "Pituitary tumor").glob("*.png") if not p.name.endswith("_mask.png")]

    for p in fig_glioma:
        samples.append((p, 0))  # glioma
    for p in fig_meningioma:
        samples.append((p, 1))  # meningioma
    for p in fig_pituitary:
        samples.append((p, 3))  # pituitary

    print(f"Figshare samples: Glioma={len(fig_glioma)}, Meningioma={len(fig_meningioma)}, Pituitary={len(fig_pituitary)}")

    # 2. Balanced healthy / no-tumor scans from Kaggle
    kag_notumor = [p for p in (config.CLASSIFICATION_TRAIN_DIR / "notumor").glob("*") if p.is_file() and not p.name.startswith(".")]
    random.seed(42)
    random.shuffle(kag_notumor)
    for p in kag_notumor[:900]:
        samples.append((p, 2))  # notumor

    # 3. Supplemental Kaggle scans for domain invariance (400 per tumor class)
    for cls_name, cls_idx in [("glioma", 0), ("meningioma", 1), ("pituitary", 3)]:
        kag_p = [p for p in (config.CLASSIFICATION_TRAIN_DIR / cls_name).glob("*") if p.is_file() and not p.name.startswith(".")]
        random.shuffle(kag_p)
        for p in kag_p[:400]:
            samples.append((p, cls_idx))

    random.shuffle(samples)
    return samples


def train_multiclass():
    print("=" * 70)
    print(" MULTI-CLASS CLINICAL BRAIN TUMOR CLASSIFIER TRAINING")
    print("=" * 70)
    print(f"Device: {config.DEVICE}")
    print(f"Classes: {config.CLASSIFICATION_CLASSES}")

    samples = prepare_balanced_samples()
    split = int(0.85 * len(samples))
    train_samples = samples[:split]
    val_samples = samples[split:]

    print(f"Total samples: {len(samples)} | Train: {len(train_samples)} | Validation: {len(val_samples)}")

    train_ds = CachedMRIDataset(train_samples, is_train=True)
    val_ds = CachedMRIDataset(val_samples, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    print("\nInitializing ResNet-18 Multi-Class Backbone...")
    model = build_triage_model(
        backbone="resnet18",
        pretrained=True,
        in_channels=1,
        dropout=0.3,
        num_classes=len(config.CLASSIFICATION_CLASSES),
    )
    model.to(config.DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    epochs = 5
    best_val_acc = 0.0

    print(f"\nTraining for {epochs} Epochs on {config.DEVICE}...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == y).sum().item()
            train_total += y.size(0)

        scheduler.step()
        train_acc = train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.cpu().numpy())

        val_acc = val_correct / val_total
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss/train_total:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss/val_total:.4f}, Acc: {val_acc*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "accuracy": val_acc,
                    "classes": config.CLASSIFICATION_CLASSES,
                    "class_to_idx": {c: i for i, c in enumerate(config.CLASSIFICATION_CLASSES)},
                },
                config.BEST_MULTICLASS_MODEL_PATH,
            )
            print(f"  -> Best model checkpoint saved to {config.BEST_MULTICLASS_MODEL_PATH.name} (Val Acc: {val_acc*100:.2f}%)")

    # Evaluation breakdown
    print("\n" + "=" * 70)
    print(" VALIDATION EVALUATION BREAKDOWN")
    print("=" * 70)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    print(f"{'Class':<15} | {'Support':<8} | {'Precision':<10} | {'Recall':<10} | {'F1-Score'}")
    print("-" * 70)
    for idx, name in enumerate(config.CLASSIFICATION_CLASSES):
        tp = np.sum((all_preds == idx) & (all_targets == idx))
        fp = np.sum((all_preds == idx) & (all_targets != idx))
        fn = np.sum((all_preds != idx) & (all_targets == idx))
        sup = np.sum(all_targets == idx)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        print(f"{name.capitalize():<15} | {sup:<8} | {prec*100:8.2f}% | {rec*100:8.2f}% | {f1:.4f}")

    # Explicit Demo Scan Verification
    print("\n" + "=" * 70)
    print(" BENCHMARKING ON DEMO CLINICAL SCANS")
    print("=" * 70)
    best_ckpt = torch.load(config.BEST_MULTICLASS_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    test_cases = [
        ("Glioma (enh_2057.png)", config.SEGMENTATION_DIR / "Glioma/enh_2057.png", "Glioma"),
        ("Meningioma (enh_610.png)", config.SEGMENTATION_DIR / "Meningioma/enh_610.png", "Meningioma"),
        ("Pituitary (enh_1204.png)", config.SEGMENTATION_DIR / "Pituitary tumor/enh_1204.png", "Pituitary"),
        ("No Tumor (Tr-no_0593.jpg)", config.CLASSIFICATION_TRAIN_DIR / "notumor/Tr-no_0593.jpg", "No Tumor"),
    ]

    for desc, path, expected in test_cases:
        if not path.is_file():
            continue
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        proc, _ = preprocess_scan(raw, None, config.DEFAULT_IMAGE_SIZE, True, "z_score")
        t = torch.from_numpy(proc).unsqueeze(0).unsqueeze(0).float().to(config.DEVICE)
        with torch.no_grad():
            probs = model.predict_proba(t)[0].cpu().numpy()
        pred_idx = np.argmax(probs)
        pred_name = "No Tumor" if config.CLASSIFICATION_CLASSES[pred_idx] == "notumor" else config.CLASSIFICATION_CLASSES[pred_idx].capitalize()
        status = "PASSED" if pred_name.lower() == expected.lower() else "FAILED"
        print(f"[{status}] {desc:<28} -> Predicted: {pred_name} ({probs[pred_idx]*100:.1f}%) | Expected: {expected}")


if __name__ == "__main__":
    train_multiclass()
