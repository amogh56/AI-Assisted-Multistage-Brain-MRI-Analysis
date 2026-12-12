#!/usr/bin/env python3
"""
Phase 5: Stage 3 & 4 — Quantification & Explainable AI (XAI) Demo Script.
Executes:
  1. Header voxel spacing metadata extraction (from .nii or 2D MRI scans).
  2. Grad-CAM visual heat-map generation via gradient hooks on ResNet-18.
  3. Precise tumor volumetry calculation in cm³ and mm³ and area in cm².
  4. Generates an integrated clinical quantification figure saved to outputs/xai_and_volumetry_demo.png.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

import config
from src.preprocessing.normalizer import preprocess_scan
from src.models.triage_classifier import build_triage_model
from src.models.unet import build_segmentation_model
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.quantification.volumetry import extract_voxel_spacing, compute_tumor_volumetry


def main():
    print("=" * 70)
    print(" PHASE 5: STAGE 3 & 4 — QUANTIFICATION & EXPLAINABLE AI (XAI)")
    print("=" * 70)

    # 1. Select sample scan
    sample_scan_path = None
    for cls_name in ["Glioma", "Meningioma", "Pituitary tumor"]:
        cls_dir = config.SEGMENTATION_DIR / cls_name
        scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")]
        if scans:
            sample_scan_path = scans[0]
            break

    if not sample_scan_path:
        raise FileNotFoundError("Could not find sample MRI scan.")

    print(f"\n[1] Target MRI Scan: {sample_scan_path.name}")
    raw_img = cv2.imread(str(sample_scan_path), cv2.IMREAD_GRAYSCALE)

    # 2. Extract Voxel Spacing
    voxel_spacing = extract_voxel_spacing(sample_scan_path, default_spacing=(1.0, 1.0, 3.0))
    print(f"  Voxel Spacing (X, Y, Z): {voxel_spacing} mm")
    print(f"  Single Voxel Volume:     {voxel_spacing[0]*voxel_spacing[1]*voxel_spacing[2]:.4f} mm³")

    # 3. Preprocess scan
    proc_img, _ = preprocess_scan(
        image=raw_img,
        mask=None,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=True,
        norm_type="z_score",
    )
    img_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).float().to(config.DEVICE)

    # 4. Explainable AI: Grad-CAM on Triage Model
    print("\n[2] Computing Explainable AI (Grad-CAM) Heatmap...")
    triage_model = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
    if config.BEST_TRIAGE_MODEL_PATH.is_file():
        ckpt = torch.load(config.BEST_TRIAGE_MODEL_PATH, map_location=config.DEVICE)
        triage_model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded triage checkpoint: {config.BEST_TRIAGE_MODEL_PATH.name}")
    triage_model.to(config.DEVICE).eval()

    # Hook onto final conv block of ResNet18 (layer4)
    target_layer = triage_model.model.layer4[-1]
    grad_cam = GradCAM(model=triage_model, target_layer=target_layer)

    cam_mask = grad_cam.generate_cam(img_tensor)
    heatmap_colored, gradcam_overlay = overlay_cam_on_image(
        image=proc_img,
        cam_mask=cam_mask,
        alpha=0.5,
    )
    print("  Grad-CAM saliency map generated successfully.")

    # 5. Precision Segmentation & Volumetry
    print("\n[3] Computing Precision Tumor Segmentation & Volumetry...")
    seg_model = build_segmentation_model(model_name="unet", in_channels=1, out_channels=1)
    if config.BEST_SEGMENTATION_MODEL_PATH.is_file():
        ckpt = torch.load(config.BEST_SEGMENTATION_MODEL_PATH, map_location=config.DEVICE)
        seg_model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded segmentation checkpoint: {config.BEST_SEGMENTATION_MODEL_PATH.name}")
    seg_model.to(config.DEVICE).eval()

    with torch.no_grad():
        pred_mask = seg_model.predict_mask(img_tensor, threshold=0.5).squeeze().cpu().numpy()

    # Compute Volumetry
    vol_metrics = compute_tumor_volumetry(pred_mask, voxel_spacing=voxel_spacing)
    print("  --- Volumetric Quantification Report ---")
    print(f"  Total Lesion Pixels:   {vol_metrics['pixel_count']} voxels")
    print(f"  Cross-Sectional Area:  {vol_metrics['area_cm2']:.4f} cm² ({vol_metrics['area_mm2']:.2f} mm²)")
    print(f"  Estimated Tumor Volume:{vol_metrics['volume_cm3']:.4f} cm³ ({vol_metrics['volume_mm3']:.2f} mm³)")
    print(f"  Maximum Diameter:      {vol_metrics['max_diameter_mm']:.2f} mm")
    if vol_metrics["centroid"]:
        print(f"  Centroid Coordinates: (X={vol_metrics['centroid'][0]}, Y={vol_metrics['centroid'][1]})")

    # 6. Generate 4-panel visual figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Panel 1: Original MRI
    axes[0].imshow(raw_img, cmap="bone")
    axes[0].set_title(f"1. Raw MRI Scan\n{sample_scan_path.name}")
    axes[0].axis("off")

    # Panel 2: Grad-CAM Overlay
    axes[1].imshow(gradcam_overlay)
    axes[1].set_title("2. Grad-CAM XAI Heatmap\n(Model Attention Focus)")
    axes[1].axis("off")

    # Panel 3: Predicted Mask
    axes[2].imshow(pred_mask, cmap="gray")
    axes[2].set_title(f"3. U-Net Segmented Mask\n({vol_metrics['pixel_count']} px)")
    axes[2].axis("off")

    # Panel 4: Segmentation Overlay with Morphometrics
    norm_img = ((proc_img - proc_img.min()) / (proc_img.max() - proc_img.min() + 1e-8) * 255).astype(np.uint8)
    overlay = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
    if vol_metrics["has_tumor"]:
        overlay[pred_mask > 0.5] = [255, 50, 50]  # Red tumor
        # Draw bounding box and centroid
        bb = vol_metrics["bounding_box"]
        if bb:
            cv2.rectangle(overlay, (bb["x"], bb["y"]), (bb["x"] + bb["width_px"], bb["y"] + bb["height_px"]), (50, 255, 50), 2)
        c = vol_metrics["centroid"]
        if c:
            cv2.circle(overlay, c, 4, (255, 255, 0), -1)

    axes[3].imshow(overlay)
    title_text = (
        f"4. Quantified Tumor Lesion\n"
        f"Vol: {vol_metrics['volume_cm3']:.3f} cm³ | Area: {vol_metrics['area_cm2']:.2f} cm²\n"
        f"Max Diameter: {vol_metrics['max_diameter_mm']:.1f} mm"
    )
    axes[3].set_title(title_text)
    axes[3].axis("off")

    plt.tight_layout()
    out_path = config.OUTPUT_DIR / "xai_and_volumetry_demo.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved XAI & Volumetry demo figure to: {out_path}]")
    print("=" * 70)


if __name__ == "__main__":
    main()
