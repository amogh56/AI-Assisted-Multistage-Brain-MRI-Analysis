"""
Data Inspection Module for Brain MRI Scans.
Supports inspection of:
  1. 2D image slices (.png, .jpg) via OpenCV
  2. 3D MRI volumes (.nii, .nii.gz) via NiBabel
  3. Full dataset directory verification (structure, class counts, dimension distribution, mask pairing)
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from collections import Counter

import cv2
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt


def inspect_2d_slice(
    image_path: str,
    mask_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Inspect a 2D Brain MRI slice and optionally its corresponding segmentation mask.
    
    Args:
        image_path: Path to the 2D scan (.png or .jpg).
        mask_path: Optional path to the binary/multiclass ground-truth mask.
        
    Returns:
        Dictionary containing image properties, channel stats, and mask metadata.
    """
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Could not decode image at {image_path}")

    # Image stats
    h, w = img.shape[:2]
    channels = 1 if len(img.shape) == 2 else img.shape[2]
    
    # Check if image is effectively grayscale (all 3 channels identical)
    is_grayscale = False
    if channels == 3:
        diff_1_2 = np.abs(img[:, :, 0].astype(int) - img[:, :, 1].astype(int)).max()
        diff_2_3 = np.abs(img[:, :, 1].astype(int) - img[:, :, 2].astype(int)).max()
        is_grayscale = (diff_1_2 == 0 and diff_2_3 == 0)

    stats = {
        "file_name": img_path.name,
        "file_size_kb": round(img_path.stat().st_size / 1024, 2),
        "dimensions": (h, w),
        "channels": channels,
        "is_grayscale_encoded": is_grayscale,
        "dtype": str(img.dtype),
        "min_intensity": float(np.min(img)),
        "max_intensity": float(np.max(img)),
        "mean_intensity": round(float(np.mean(img)), 2),
        "std_intensity": round(float(np.std(img)), 2),
    }

    # Mask stats if provided
    if mask_path:
        m_path = Path(mask_path)
        if m_path.is_file():
            mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                unique_vals = [int(v) for v in np.unique(mask)]
                # Tumor pixels: in this dataset, masks use 255 for tumor foreground, 0-3 for background
                tumor_pixels = int(np.sum(mask > 127))
                total_pixels = mask.size
                tumor_ratio = round((tumor_pixels / total_pixels) * 100, 3)

                stats["mask"] = {
                    "file_name": m_path.name,
                    "dimensions": mask.shape,
                    "dtype": str(mask.dtype),
                    "unique_values": unique_vals,
                    "tumor_pixels_count": tumor_pixels,
                    "tumor_area_percentage": tumor_ratio,
                    "dimension_match": (mask.shape[:2] == (h, w)),
                }
        else:
            stats["mask"] = {"error": f"Mask file not found at {mask_path}"}

    return stats


def inspect_nifti(nii_path: str) -> Dict[str, Any]:
    """
    Inspect a 3D NIfTI neuroimaging volume (.nii or .nii.gz) using NiBabel.
    Extracts volume dimensions, voxel spacing, affine transformation, and header metadata.
    
    Args:
        nii_path: Path to the .nii or .nii.gz volume.
        
    Returns:
        Dictionary containing header metadata and volumetric statistics.
    """
    path = Path(nii_path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {nii_path}")

    img = nib.load(str(path))
    header = img.header
    data = img.get_fdata()

    zooms = header.get_zooms()
    affine = img.affine

    return {
        "file_name": path.name,
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "shape": img.shape,
        "voxel_dimensions_mm": [round(float(z), 3) for z in zooms],
        "data_dtype": str(header.get_data_dtype()),
        "affine_shape": affine.shape,
        "affine_matrix": affine.tolist(),
        "min_intensity": float(np.min(data)),
        "max_intensity": float(np.max(data)),
        "mean_intensity": round(float(np.mean(data)), 3),
        "std_intensity": round(float(np.std(data)), 3),
        "non_zero_voxels": int(np.count_nonzero(data)),
        "qform_code": int(header["qform_code"]),
        "sform_code": int(header["sform_code"]),
    }


def inspect_dataset_structure(dataset_dir: str) -> Dict[str, Any]:
    """
    Verify complete directory structure, scan-mask pairing, and shape distributions.
    
    Args:
        dataset_dir: Path to the root DATASET directory.
        
    Returns:
        Structured dictionary summarizing segmentation and classification subsets.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {dataset_dir}")

    summary: Dict[str, Any] = {
        "dataset_path": str(root.resolve()),
        "segmentation": {},
        "classification": {},
    }

    # 1. Segmentation Dataset Verification
    seg_dir = root / "Segmentation"
    if seg_dir.is_dir():
        classes = [d.name for d in seg_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        seg_summary = {
            "classes": classes,
            "class_counts": {},
            "total_images": 0,
            "total_masks": 0,
            "paired_scans": 0,
            "missing_masks": 0,
            "shape_distribution": Counter(),
        }

        for cls_name in classes:
            cls_path = seg_dir / cls_name
            # Scans do not end with _mask.png
            all_pngs = list(cls_path.glob("*.png"))
            masks = [p for p in all_pngs if p.name.endswith("_mask.png")]
            scans = [p for p in all_pngs if not p.name.endswith("_mask.png")]

            paired = 0
            missing = 0
            for scan in scans:
                expected_mask = scan.with_name(scan.stem + "_mask.png")
                if expected_mask.is_file():
                    paired += 1
                else:
                    missing += 1

            seg_summary["class_counts"][cls_name] = {
                "scans": len(scans),
                "masks": len(masks),
                "paired": paired,
                "missing_masks": missing,
            }
            seg_summary["total_images"] += len(scans)
            seg_summary["total_masks"] += len(masks)
            seg_summary["paired_scans"] += paired
            seg_summary["missing_masks"] += missing

            # Sample shapes for distribution (first 25 in each class)
            for scan in scans[:25]:
                img = cv2.imread(str(scan))
                if img is not None:
                    seg_summary["shape_distribution"][str(img.shape)] += 1

        summary["segmentation"] = seg_summary

    # 2. Classification Dataset Verification
    cls_dir = root / "classification"
    if cls_dir.is_dir():
        cls_summary = {"splits": {}}
        for split in ["Training", "Testing"]:
            split_dir = cls_dir / split
            if split_dir.is_dir():
                subclasses = [d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
                split_counts = {}
                total_split_images = 0
                for sc in subclasses:
                    imgs = [p for p in (split_dir / sc).glob("*") if p.is_file() and not p.name.startswith(".")]
                    split_counts[sc] = len(imgs)
                    total_split_images += len(imgs)
                cls_summary["splits"][split] = {
                    "classes": split_counts,
                    "total": total_split_images,
                }
        summary["classification"] = cls_summary

    return summary


def plot_sample_pair(
    image_path: str,
    mask_path: str,
    output_path: Optional[str] = None
) -> None:
    """
    Generate and save a visual side-by-side plot of raw MRI scan, ground-truth mask,
    and overlaid tumor boundary.
    """
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    binary_mask = (mask > 127).astype(np.uint8)

    # Create overlay (red boundary)
    overlay = img_rgb.copy()
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original Scan\n{Path(image_path).name}")
    axes[0].axis("off")

    axes[1].imshow(binary_mask, cmap="gray")
    axes[1].set_title(f"Tumor Mask (Binary)\nArea: {np.sum(binary_mask)} px")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Tumor Overlay (Red Contour)")
    axes[2].axis("off")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
