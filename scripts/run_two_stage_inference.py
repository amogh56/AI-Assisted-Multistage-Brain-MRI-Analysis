#!/usr/bin/env python3
"""
Multi-Stage Brain MRI Analysis Pipeline (Execution matching Synopsis).
Stages:
  Stage 1: Data Ingestion & Preprocessing (Skull stripping, resizing 256x256, Z-score normalization)
  Stage 2: Tumor Detection & Triage (ResNet-18 CNN -> Tumor / No Tumor, Confidence %)
  Stage 3: Precision Tumor Segmentation (2D U-Net -> Lesion Boundary Mask)
  Stage 4: Quantitative Tumor Volumetry (Voxel Volume Δx×Δy×Δz, Tumor Volume in cm³, Area in cm²)
  Stage 5: Explainable Visualization (Grad-CAM Saliency Heatmap)
  Stage 6: Combined Visual Report Generation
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
from src.preprocessing.mri_validator import validate_brain_mri
from src.models.triage_classifier import build_triage_model
from src.models.unet import build_segmentation_model
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.quantification.volumetry import extract_voxel_spacing, compute_tumor_volumetry


def run_pipeline(
    image_path: str,
    triage_checkpoint = config.BEST_TRIAGE_MODEL_PATH,
    seg_checkpoint = config.BEST_SEGMENTATION_MODEL_PATH,
    triage_threshold: float = 0.5,
    seg_threshold: float = 0.5,
    spacing: tuple = (1.0, 1.0, 3.0),
    device: torch.device = config.DEVICE,
):
    print("=" * 75)
    print(" AI-ASSISTED MULTISTAGE BRAIN MRI ANALYSIS (SYNOPSIS PIPELINE)")
    print("=" * 75)
    print(f"Target Scan: {image_path}")

    # =========================================================================
    # Stage 1: Data Ingestion and Preprocessing
    # =========================================================================
    print("\n[Stage 1] Preprocessing: Quality Check, Skull-Stripping, 256x256 Resampling & Normalization...")
    raw_color = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if raw_color is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Stage 1 Quality Check: Radiological Validation
    is_valid, val_msg, val_diag = validate_brain_mri(raw_color)
    if not is_valid:
        print(f"  ❌ REJECTED by Stage 1 Quality Check: {val_msg}")
        print("  🛡️ Guardrail Activated: Input is a non-radiological photo/screenshot. Analysis stopped to prevent false alarms.")
        return

    raw_img = cv2.cvtColor(raw_color, cv2.COLOR_BGR2GRAY)
    proc_img, _ = preprocess_scan(
        image=raw_img,
        mask=None,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=True,
        norm_type="z_score",
    )
    img_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).float().to(device)
    print(f"  ✓ Valid cranial MRI scan verified. Standardized input tensor: {tuple(img_tensor.shape)}")

    # =========================================================================
    # Stage 2: Tumor Detection and Triage (CNN)
    # =========================================================================
    print("\n[Stage 2] Tumor Detection & Triage Screening (ResNet-18 CNN)...")
    triage_model = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
    if Path(triage_checkpoint).is_file():
        ckpt = torch.load(triage_checkpoint, map_location=device)
        triage_model.load_state_dict(ckpt["model_state_dict"])
        print(f"  ✓ Loaded triage checkpoint: {Path(triage_checkpoint).name}")
    else:
        print(f"  ⚠ Checkpoint {triage_checkpoint} not found. Running initialized model.")

    triage_model.to(device).eval()

    with torch.no_grad():
        tumor_prob = triage_model.predict_proba(img_tensor).item()

    is_tumor = bool(tumor_prob >= triage_threshold)
    detection_result = "Tumor" if is_tumor else "No Tumor"
    confidence_pct = tumor_prob * 100
    print(f"  • Detection Result:     {detection_result}")
    print(f"  • Prediction Confidence: {confidence_pct:.2f}%")
    print(f"  • Triage Action:        {'Proceed to Segmentation & Volumetry' if is_tumor else 'Non-pathological scan (Bypassing segmentation)'}")

    # =========================================================================
    # Stage 5: Explainable Visualization (Grad-CAM)
    # =========================================================================
    print("\n[Stage 5] Generating Explainable Grad-CAM Heatmap...")
    gradcam = GradCAM(model=triage_model, target_layer=triage_model.model.layer4[-1])
    cam_mask = gradcam.generate_cam(img_tensor)
    cam_rgb, gradcam_overlay = overlay_cam_on_image(image=proc_img, cam_mask=cam_mask, alpha=0.5)
    print(f"  ✓ Grad-CAM saliency computed on ResNet-18 layer4 (Peak attention: {np.max(cam_mask):.3f})")

    # =========================================================================
    # Stage 3: Precision Tumor Segmentation (U-Net)
    # =========================================================================
    pred_mask = np.zeros(config.DEFAULT_IMAGE_SIZE, dtype=np.uint8)
    if is_tumor:
        print("\n[Stage 3] Precision Tumor Segmentation (2D U-Net)...")
        seg_model = build_segmentation_model(model_name="unet", in_channels=1, out_channels=1)
        if Path(seg_checkpoint).is_file():
            ckpt = torch.load(seg_checkpoint, map_location=device)
            seg_model.load_state_dict(ckpt["model_state_dict"])
            print(f"  ✓ Loaded segmentation checkpoint: {Path(seg_checkpoint).name}")
        else:
            print(f"  ⚠ Checkpoint {seg_checkpoint} not found.")

        seg_model.to(device).eval()
        with torch.no_grad():
            pred_mask_tensor = seg_model.predict_mask(img_tensor, threshold=seg_threshold)
            pred_mask = pred_mask_tensor.squeeze().cpu().numpy().astype(np.uint8)

        tumor_pixels = int(np.sum(pred_mask))
        print(f"  ✓ Delineated Lesion Mask: {tumor_pixels} tumor pixels")
    else:
        print("\n[Stage 3] Precision Tumor Segmentation: Bypassed (Healthy scan - 0 tumor pixels)")

    # =========================================================================
    # Stage 4: Quantitative Tumor Volumetry
    # =========================================================================
    print("\n[Stage 4] Quantitative Tumor Volumetry...")
    sx, sy, sz = spacing
    vol_metrics = compute_tumor_volumetry(pred_mask, voxel_spacing=spacing)
    print(f"  • Voxel Spacing (Δx, Δy, Δz): ({sx}, {sy}, {sz}) mm")
    print(f"  • Voxel Volume:               {vol_metrics['voxel_volume_mm3']:.3f} mm³")
    print(f"  • Tumor Voxels:               {vol_metrics['pixel_count']} voxels")
    print(f"  • Cross-Sectional Area:       {vol_metrics['surface_area_cm2']:.4f} cm² ({vol_metrics['surface_area_mm2']:.2f} mm²)")
    print(f"  • Calculated Tumor Volume:    {vol_metrics['tumor_volume_cm3']:.4f} cm³ ({vol_metrics['tumor_volume_mm3']:.2f} mm³)")
    if vol_metrics["has_tumor"]:
        print(f"  • Lesion Centroid:            {vol_metrics['centroid']}")
        print(f"  • Max Caliper Dimension:      {vol_metrics['max_diameter_mm']:.2f} mm")

    # =========================================================================
    # Stage 6: Combined Visual Report (Multi-Viewport)
    # =========================================================================
    print("\n[Stage 6] Assembling Multi-Viewport Visual Report...")
    norm_img = ((proc_img - proc_img.min()) / (proc_img.max() - proc_img.min() + 1e-8) * 255).astype(np.uint8)
    seg_overlay = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
    if vol_metrics["has_tumor"]:
        seg_overlay[pred_mask > 0.5] = [255, 40, 40]  # Red lesion
        bb = vol_metrics["bounding_box"]
        if bb:
            cv2.rectangle(
                seg_overlay,
                (bb["x"], bb["y"]),
                (bb["x"] + bb["width_px"], bb["y"] + bb["height_px"]),
                (40, 255, 40),
                2,
            )
        c = vol_metrics["centroid"]
        if c:
            cv2.circle(seg_overlay, c, 4, (255, 255, 0), -1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(raw_img, cmap="bone")
    axes[0].set_title(f"1. Ingested Brain MRI\n{Path(image_path).name}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gradcam_overlay)
    axes[1].set_title(f"2. Stage 5: Grad-CAM XAI\nDetection: {detection_result} ({confidence_pct:.1f}%)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(pred_mask * 255, cmap="gray")
    axes[2].set_title(f"3. Stage 3: U-Net Lesion Mask\n{vol_metrics['pixel_count']} Tumor Pixels", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(seg_overlay)
    axes[3].set_title(f"4. Stage 4: Quantified Lesion\nVol: {vol_metrics['tumor_volume_cm3']:.3f} cm³ | Area: {vol_metrics['surface_area_cm2']:.2f} cm²", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    plt.tight_layout()
    out_fig = config.OUTPUT_DIR / "two_stage_inference_demo.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved combined report to: {out_fig}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Stage Brain MRI Analysis Pipeline")
    parser.add_argument("--image", type=str, default=None, help="Path to brain MRI image")
    parser.add_argument("--sx", type=float, default=1.0, help="In-plane spacing X (mm)")
    parser.add_argument("--sy", type=float, default=1.0, help="In-plane spacing Y (mm)")
    parser.add_argument("--sz", type=float, default=3.0, help="Slice thickness Z (mm)")
    args = parser.parse_args()

    sample_scan = args.image
    if sample_scan is None:
        # Default to first available segmentation scan
        for cls_name in ["Glioma", "Meningioma", "Pituitary tumor"]:
            cls_dir = config.SEGMENTATION_DIR / cls_name
            scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")]
            if scans:
                sample_scan = str(scans[0])
                break

    if sample_scan:
        run_pipeline(sample_scan, spacing=(args.sx, args.sy, args.sz))
    else:
        print("No MRI scan found to test.")
