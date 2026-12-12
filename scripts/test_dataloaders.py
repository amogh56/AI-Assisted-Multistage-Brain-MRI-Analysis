#!/usr/bin/env python3
"""
Phase 2: PyTorch DataLoader Configuration & Verification Script.
Benchmarks:
  1. Segmentation Dataset instantiation and deterministic splitting (Train / Val / Test).
  2. Batch generation via PyTorch DataLoader.
  3. Tensor shape, dtype, and intensity range validation.
  4. Device transfer verification (Apple Silicon MPS / CUDA / CPU).
  5. Visual batch grid figure saved to outputs/dataloader_batch_sample.png.
"""

import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import matplotlib.pyplot as plt

import config
from src.data.dataset import create_segmentation_dataloaders, BrainTumorClassificationDataset
from torch.utils.data import DataLoader


def main():
    print("=" * 70)
    print(" PHASE 2: PYTORCH DATASET & DATALOADER CONFIGURATION")
    print("=" * 70)

    # 1. Instantiate Segmentation DataLoaders
    batch_size = 8
    target_dim = config.DEFAULT_IMAGE_SIZE  # (256, 256)
    print(f"\n[1] Building Segmentation DataLoaders (Batch Size: {batch_size}, Image Dim: {target_dim})...")
    
    t0 = time.time()
    train_loader, val_loader, test_loader = create_segmentation_dataloaders(
        root_dir=config.SEGMENTATION_DIR,
        batch_size=batch_size,
        val_split=0.15,
        test_split=0.10,
        target_size=target_dim,
        do_skull_strip=True,
        norm_type="z_score",
        as_grayscale=True,
        num_workers=0,  # 0 for safe interactive script execution
    )
    init_time = time.time() - t0
    print(f"DataLoaders created in {init_time:.2f}s")
    print(f"  * Train samples: {len(train_loader.dataset):4d} ({len(train_loader)} batches)")
    print(f"  * Val samples:   {len(val_loader.dataset):4d} ({len(val_loader)} batches)")
    print(f"  * Test samples:  {len(test_loader.dataset):4d} ({len(test_loader)} batches)")

    # 2. Iterate and inspect first training batch
    print("\n[2] Fetching and verifying first training batch...")
    t1 = time.time()
    batch = next(iter(train_loader))
    batch_time = time.time() - t1

    images = batch["image"]
    masks = batch["mask"]
    classes = batch["class_name"]

    print(f"  Batch fetched in: {batch_time:.3f}s")
    print(f"  Images Tensor: Shape={images.shape}, Dtype={images.dtype}")
    print(f"  Images Stats:  Min={images.min().item():.3f}, Max={images.max().item():.3f}, Mean={images.mean().item():.3f}, Std={images.std().item():.3f}")
    print(f"  Masks Tensor:  Shape={masks.shape}, Dtype={masks.dtype}")
    print(f"  Masks Stats:   Unique values={torch.unique(masks).tolist()}")
    print(f"  Sample tumor classes in batch: {classes[:4]}")

    # Assertions for programmatic correctness
    assert images.shape == (batch_size, 1, target_dim[0], target_dim[1]), f"Unexpected image shape {images.shape}"
    assert masks.shape == (batch_size, 1, target_dim[0], target_dim[1]), f"Unexpected mask shape {masks.shape}"
    assert images.dtype == torch.float32, f"Expected float32 images, got {images.dtype}"
    assert masks.dtype == torch.float32, f"Expected float32 masks, got {masks.dtype}"

    # 3. Device compatibility check
    print(f"\n[3] Testing Device Transfer to {config.DEVICE}...")
    images_device = images.to(config.DEVICE)
    masks_device = masks.to(config.DEVICE)
    print(f"  Successfully moved batch to {config.DEVICE}:")
    print(f"    images_device.device: {images_device.device}")
    print(f"    masks_device.device:  {masks_device.device}")

    # 4. Save visual batch sample figure
    print("\n[4] Generating batch visualization grid...")
    num_samples_to_plot = min(4, batch_size)
    fig, axes = plt.subplots(num_samples_to_plot, 3, figsize=(12, 3 * num_samples_to_plot))

    for i in range(num_samples_to_plot):
        img_np = images[i, 0].cpu().numpy()
        mask_np = masks[i, 0].cpu().numpy()
        cls_name = classes[i]

        # Normalized image
        axes[i, 0].imshow(img_np, cmap="bone")
        axes[i, 0].set_title(f"Preprocessed Scan ({cls_name})\nShape: {img_np.shape}")
        axes[i, 0].axis("off")

        # Mask
        axes[i, 1].imshow(mask_np, cmap="gray")
        axes[i, 1].set_title(f"Binary Mask\nTumor Area: {int(mask_np.sum())} px")
        axes[i, 1].axis("off")

        # Overlay
        img_vis = ((img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8) * 255).astype("uint8")
        overlay = plt.cm.bone(img_vis)[:, :, :3]
        overlay[mask_np > 0.5] = [1.0, 0.2, 0.2]  # Red tumor overlay

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Scan + Mask Overlay")
        axes[i, 2].axis("off")

    plt.tight_layout()
    batch_plot_path = config.OUTPUT_DIR / "dataloader_batch_sample.png"
    plt.savefig(batch_plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Saved batch grid figure to: {batch_plot_path}]")

    # 5. Quick Classification Dataset check
    print("\n[5] Verifying Classification DataLoader (for DATASET/classification)...")
    cls_ds = BrainTumorClassificationDataset(
        root_dir=config.CLASSIFICATION_TRAIN_DIR,
        target_size=target_dim,
        do_skull_strip=True,
    )
    cls_loader = DataLoader(cls_ds, batch_size=4, shuffle=True)
    cls_batch = next(iter(cls_loader))
    print(f"  Classification Batch: Images={cls_batch['image'].shape}, Labels={cls_batch['label']}, Classes={cls_batch['class_name']}")

    print("\n" + "=" * 70)
    print(" PyTorch Dataset & DataLoader verification complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
