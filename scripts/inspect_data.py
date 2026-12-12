#!/usr/bin/env python3
"""
Phase 1: Dataset Acquisition & Exploration Script.
Inspects:
  1. Full dataset directory structure (Segmentation & Classification).
  2. 2D Brain MRI slices and ground-truth segmentation masks (dimensions, dtypes, intensities).
  3. 3D NIfTI neuroimaging volume headers (.nii) via NiBabel.
  4. Generates a visual exploration figure saved to outputs/.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.data.inspector import (
    inspect_dataset_structure,
    inspect_2d_slice,
    inspect_nifti,
    plot_sample_pair,
)


def main():
    print("=" * 70)
    print(" PHASE 1: BRAIN MRI DATASET ACQUISITION & EXPLORATION")
    print("=" * 70)

    # 1. Dataset Structure Inspection
    print(f"\n[1] Inspecting dataset directory structure at: {config.DATASET_DIR}")
    dataset_summary = inspect_dataset_structure(str(config.DATASET_DIR))

    seg_info = dataset_summary.get("segmentation", {})
    if seg_info:
        print("\n--- Segmentation Dataset Summary ---")
        print(f"Classes Detected: {seg_info['classes']}")
        print(f"Total MRI Scans:  {seg_info['total_images']}")
        print(f"Total Masks:      {seg_info['total_masks']}")
        print(f"Paired Scans:     {seg_info['paired_scans']}")
        print(f"Missing Masks:    {seg_info['missing_masks']}")
        print("Class Breakdown:")
        for cls_name, counts in seg_info["class_counts"].items():
            print(f"  * {cls_name:16s}: {counts['scans']} scans, {counts['masks']} masks (Paired: {counts['paired']})")
        print(f"Image Resolution Profile: {dict(seg_info['shape_distribution'])}")

    cls_info = dataset_summary.get("classification", {})
    if cls_info and "splits" in cls_info:
        print("\n--- Classification Dataset Summary ---")
        for split, details in cls_info["splits"].items():
            print(f"Split [{split}]: {details['total']} images")
            for sub_cls, count in details["classes"].items():
                print(f"  * {sub_cls:14s}: {count} images")

    # 2. Detailed 2D Slice Inspection with OpenCV
    print("\n" + "=" * 70)
    print("[2] Detailed 2D Brain MRI Slice Inspection (via OpenCV)")
    print("=" * 70)
    
    sample_scan = None
    sample_mask = None
    for cls_name in ["Glioma", "Meningioma", "Pituitary tumor"]:
        cls_dir = config.SEGMENTATION_DIR / cls_name
        if cls_dir.is_dir():
            scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")]
            if scans:
                sample_scan = scans[0]
                sample_mask = sample_scan.with_name(sample_scan.stem + "_mask.png")
                break

    if sample_scan and sample_mask.is_file():
        stats = inspect_2d_slice(str(sample_scan), str(sample_mask))
        print(f"Inspecting file: {stats['file_name']}")
        print(f"  File size:          {stats['file_size_kb']} KB")
        print(f"  Dimensions:         {stats['dimensions']} (Height x Width)")
        print(f"  Channels:           {stats['channels']}")
        print(f"  Grayscale encoding: {stats['is_grayscale_encoded']}")
        print(f"  Data type:          {stats['dtype']}")
        print(f"  Intensity range:    [{stats['min_intensity']} .. {stats['max_intensity']}]")
        print(f"  Mean intensity:     {stats['mean_intensity']} (std: {stats['std_intensity']})")
        
        mask_stats = stats.get("mask", {})
        if mask_stats:
            print("\nMask Properties:")
            print(f"  Mask file:          {mask_stats['file_name']}")
            print(f"  Dimensions:         {mask_stats['dimensions']}")
            print(f"  Unique values:      {mask_stats['unique_values']} (Background vs Tumor)")
            print(f"  Tumor pixel count:  {mask_stats['tumor_pixels_count']} px")
            print(f"  Tumor area fraction:{mask_stats['tumor_area_percentage']}% of slice")
            print(f"  Dimension matched:  {mask_stats['dimension_match']}")

        # Plot sample pair
        out_fig = config.OUTPUT_DIR / "sample_pair_inspection.png"
        plot_sample_pair(str(sample_scan), str(sample_mask), str(out_fig))
        print(f"\n[Saved visual inspection figure to: {out_fig}]")

    # 3. 3D NIfTI Volume Header Inspection via NiBabel
    print("\n" + "=" * 70)
    print("[3] 3D NIfTI Neuroimaging Volume Inspection (via NiBabel)")
    print("=" * 70)
    
    # Locate sample .nii volume from nibabel package or create a synthetic test volume
    nii_sample_path = Path(config.BASE_DIR) / "venv/lib/python3.9/site-packages/nibabel/tests/data/anatomical.nii"
    if not nii_sample_path.is_file():
        # Fallback to any .nii in venv
        found_niis = list(Path(config.BASE_DIR).glob("venv/**/anatomical.nii"))
        if found_niis:
            nii_sample_path = found_niis[0]

    if nii_sample_path.is_file():
        nii_stats = inspect_nifti(str(nii_sample_path))
        print(f"Inspecting NIfTI file: {nii_stats['file_name']}")
        print(f"  File size:          {nii_stats['file_size_mb']} MB")
        print(f"  Volume shape:       {nii_stats['shape']} (3D Array)")
        print(f"  Voxel dimensions:   {nii_stats['voxel_dimensions_mm']} mm (Voxel Spacing/Zooms)")
        print(f"  Data type:          {nii_stats['data_dtype']}")
        print(f"  Affine shape:       {nii_stats['affine_shape']}")
        print(f"  Affine matrix:\n    " + "\n    ".join(str(row) for row in nii_stats['affine_matrix']))
        print(f"  Intensity range:    [{nii_stats['min_intensity']} .. {nii_stats['max_intensity']}]")
        print(f"  Mean intensity:     {nii_stats['mean_intensity']} (std: {nii_stats['std_intensity']})")
        print(f"  Non-zero voxels:    {nii_stats['non_zero_voxels']}")
        print(f"  Qform/Sform codes:  qform={nii_stats['qform_code']}, sform={nii_stats['sform_code']}")
    else:
        print("Note: Sample anatomical.nii not found in expected path. NiBabel loader ready for user .nii scans.")

    print("\n" + "=" * 70)
    print(" Phase 1 Data Exploration complete successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
