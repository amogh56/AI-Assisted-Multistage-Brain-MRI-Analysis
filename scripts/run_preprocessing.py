#!/usr/bin/env python3
"""
Phase 2: Preprocessing Pipeline Demonstration Script.
Executes and benchmarks:
  1. 2D Skull-Stripping (Intensity thresholding + morphological operations).
  2. Spatial Resampling to uniform 256x256 dimensions.
  3. Z-Score intensity normalization (both global and foreground-aware).
  4. Generates a multi-stage visual comparison figure in outputs/preprocessing_pipeline_demo.png.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import matplotlib.pyplot as plt

import config
from src.preprocessing.skull_stripping import skull_strip_2d, extract_brain_mask_2d
from src.preprocessing.normalizer import (
    resize_image,
    resize_mask,
    z_score_normalize,
    foreground_z_score_normalize,
    preprocess_scan,
)


def main():
    print("=" * 70)
    print(" PHASE 2: PREPROCESSING PIPELINE IMPLEMENTATION & DEMO")
    print("=" * 70)

    # 1. Select sample scan and mask
    sample_scan_path = None
    for cls_name in ["Glioma", "Meningioma", "Pituitary tumor"]:
        cls_dir = config.SEGMENTATION_DIR / cls_name
        scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")]
        if scans:
            sample_scan_path = scans[0]
            sample_mask_path = sample_scan_path.with_name(sample_scan_path.stem + "_mask.png")
            break

    if not sample_scan_path or not sample_mask_path.is_file():
        raise FileNotFoundError("Could not find sample scan/mask in dataset.")

    print(f"\n[Step 0] Loading raw MRI scan: {sample_scan_path.name}")
    raw_img = cv2.imread(str(sample_scan_path), cv2.IMREAD_GRAYSCALE)
    raw_mask = cv2.imread(str(sample_mask_path), cv2.IMREAD_GRAYSCALE)
    print(f"  Raw Image Shape: {raw_img.shape}, Min: {raw_img.min()}, Max: {raw_img.max()}, Mean: {raw_img.mean():.2f}")
    print(f"  Raw Mask Shape:  {raw_mask.shape}, Unique labels: {np.unique(raw_mask)}")

    # 2. Skull-Stripping
    print("\n[Step 1] Applying Skull-Stripping (Otsu threshold + Morphological Opening/Closing)...")
    stripped_img, brain_mask = skull_strip_2d(raw_img, return_mask=True)
    brain_ratio = np.count_nonzero(brain_mask) / brain_mask.size * 100
    print(f"  Intracranial brain volume ratio: {brain_ratio:.2f}% of slice area")
    print(f"  Stripped Image Mean: {stripped_img.mean():.2f}, Max: {stripped_img.max()}")

    # 3. Resampling to 256x256
    target_dim = config.DEFAULT_IMAGE_SIZE  # (256, 256)
    print(f"\n[Step 2] Resampling to uniform dimension: {target_dim}...")
    resized_img = resize_image(stripped_img, target_size=target_dim, interpolation=cv2.INTER_LINEAR)
    resized_mask = resize_mask(raw_mask, target_size=target_dim)
    binary_tumor_mask = (resized_mask > 127).astype(np.float32)
    print(f"  Resampled Image Shape: {resized_img.shape}")
    print(f"  Resampled Mask Shape:  {binary_tumor_mask.shape}, Tumor area: {int(np.sum(binary_tumor_mask))} px")

    # 4. Z-Score Normalization
    print("\n[Step 3] Applying Z-Score Normalization...")
    norm_global = z_score_normalize(resized_img)
    norm_fg = foreground_z_score_normalize(resized_img, brain_mask=resize_mask(brain_mask, target_size=target_dim))
    print(f"  Global Z-score:     Mean: {norm_global.mean():.4f}, Std: {norm_global.std():.4f}")
    fg_pixels = norm_fg[resized_img > 0]
    print(f"  Foreground Z-score: Brain Mean: {fg_pixels.mean():.4f}, Brain Std: {fg_pixels.std():.4f}")

    # 5. End-to-end unified function test
    print("\n[Step 4] Validating end-to-end preprocess_scan() API...")
    final_img, final_mask = preprocess_scan(
        image=raw_img,
        mask=raw_mask,
        target_size=target_dim,
        do_skull_strip=True,
        norm_type="z_score",
    )
    print(f"  Final Image: Shape={final_img.shape}, Dtype={final_img.dtype}, Range=[{final_img.min():.2f}, {final_img.max():.2f}]")
    print(f"  Final Mask:  Shape={final_mask.shape}, Dtype={final_mask.dtype}, Unique={np.unique(final_mask)}")

    # 6. Generate Multi-panel Visualization
    print("\n[Step 5] Generating visualization figure...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # (0, 0) Raw image
    axes[0, 0].imshow(raw_img, cmap="bone")
    axes[0, 0].set_title(f"1. Raw MRI Scan (512x512)\n{sample_scan_path.name}")
    axes[0, 0].axis("off")

    # (0, 1) Brain Mask
    axes[0, 1].imshow(brain_mask, cmap="gray")
    axes[0, 1].set_title("2. Intracranial Brain Mask\n(Morphological Extraction)")
    axes[0, 1].axis("off")

    # (0, 2) Skull-Stripped
    axes[0, 2].imshow(stripped_img, cmap="bone")
    axes[0, 2].set_title("3. Skull-Stripped Brain\n(Skull & Scalp Suppressed)")
    axes[0, 2].axis("off")

    # (1, 0) Resampled
    axes[1, 0].imshow(resized_img, cmap="bone")
    axes[1, 0].set_title("4. Resampled Slice\n(256 x 256 Bilinear)")
    axes[1, 0].axis("off")

    # (1, 1) Z-Score Normalized
    im_norm = axes[1, 1].imshow(final_img, cmap="viridis")
    axes[1, 1].set_title(f"5. Z-Score Normalized\nμ={final_img.mean():.2f}, σ={final_img.std():.2f}")
    axes[1, 1].axis("off")
    fig.colorbar(im_norm, ax=axes[1, 1], fraction=0.046, pad=0.04)

    # (1, 2) Resampled Tumor Mask + Overlay
    overlay = cv2.cvtColor(cv2.normalize(resized_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(final_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("6. Ground-Truth Tumor Mask Overlay\n(Red: 256x256 Tumor Target)")
    axes[1, 2].axis("off")

    plt.tight_layout()
    output_fig_path = config.OUTPUT_DIR / "preprocessing_pipeline_demo.png"
    plt.savefig(output_fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Saved demonstration figure to: {output_fig_path}]")

    print("\n" + "=" * 70)
    print(" Phase 2 Preprocessing Pipeline executed and verified successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
