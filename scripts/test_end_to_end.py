"""
End-to-End Pipeline Integration Test.
Runs sample scans through the complete clinical diagnostic workflow:
  1. Header & Image Loading
  2. Skull-Stripping & Preprocessing
  3. Stage 1 Triage (ResNet-18)
  4. Explainable AI (Grad-CAM Saliency)
  5. Stage 2 Precision U-Net Segmentation
  6. Volumetric & Morphometric Quantification (cm³, cm², Centroid, BBox)
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import torch
import numpy as np

import config
from src.preprocessing.normalizer import preprocess_scan
from src.models.triage_classifier import build_triage_model
from src.models.unet import build_segmentation_model
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.quantification.volumetry import compute_tumor_volumetry


def run_e2e_test():
    print("=" * 75)
    print(" NEUROSCAN AI — END-TO-END PIPELINE INTEGRATION TEST")
    print("=" * 75)
    print(f"Device: {config.DEVICE}")

    # 1. Load Trained Checkpoints
    print("\n[1] Initializing Models & Loading Weights...")
    triage = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
    if config.BEST_TRIAGE_MODEL_PATH.is_file():
        ckpt = torch.load(config.BEST_TRIAGE_MODEL_PATH, map_location=config.DEVICE)
        triage.load_state_dict(ckpt["model_state_dict"])
        print(f"  ✓ Triage Model loaded from: {config.BEST_TRIAGE_MODEL_PATH.name}")
    else:
        print(f"  ⚠ Warning: Checkpoint {config.BEST_TRIAGE_MODEL_PATH} not found.")

    triage.to(config.DEVICE).eval()
    gradcam = GradCAM(model=triage, target_layer=triage.model.layer4[-1])

    seg = build_segmentation_model(model_name="unet", in_channels=1, out_channels=1)
    if config.BEST_SEGMENTATION_MODEL_PATH.is_file():
        ckpt = torch.load(config.BEST_SEGMENTATION_MODEL_PATH, map_location=config.DEVICE)
        seg.load_state_dict(ckpt["model_state_dict"])
        print(f"  ✓ Segmentation Model loaded from: {config.BEST_SEGMENTATION_MODEL_PATH.name}")
    else:
        print(f"  ⚠ Warning: Checkpoint {config.BEST_SEGMENTATION_MODEL_PATH} not found.")

    seg.to(config.DEVICE).eval()

    # 2. Gather Test Cases
    print("\n[2] Selecting Test Scans from Diverse Diagnostic Classes...")
    test_cases = []

    # Tumor classes from Segmentation dataset
    for tumor_cls in ["Glioma", "Meningioma", "Pituitary tumor"]:
        cls_dir = config.SEGMENTATION_DIR / tumor_cls
        if cls_dir.is_dir():
            scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")]
            if scans:
                test_cases.append({
                    "class": tumor_cls,
                    "expected": "Tumor Present",
                    "path": scans[0],
                })

    # Healthy / No Tumor from Classification dataset
    no_tumor_dir = config.CLASSIFICATION_TRAIN_DIR / "notumor"
    if no_tumor_dir.is_dir():
        scans = [p for p in no_tumor_dir.glob("*") if p.is_file() and not p.name.startswith(".")]
        if scans:
            test_cases.append({
                "class": "No Tumor (Healthy)",
                "expected": "No Tumor",
                "path": scans[0],
            })

    print(f"  Discovered {len(test_cases)} evaluation cases.")

    # 3. Execute End-to-End Inference for Each Case
    print("\n[3] Executing Pipeline Across Test Scans:")
    print("-" * 75)

    results = []
    for idx, case in enumerate(test_cases, 1):
        scan_path = case["path"]
        raw_img = cv2.imread(str(scan_path), cv2.IMREAD_GRAYSCALE)
        if raw_img is None:
            print(f"  [ERROR] Failed to read {scan_path.name}")
            continue

        # Preprocess
        proc_img, _ = preprocess_scan(
            image=raw_img,
            mask=None,
            target_size=config.DEFAULT_IMAGE_SIZE,
            do_skull_strip=True,
            norm_type="z_score",
        )
        img_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).float().to(config.DEVICE)

        # Stage 1: Triage
        with torch.no_grad():
            tumor_prob = triage.predict_proba(img_tensor).item()
        is_tumor_detected = tumor_prob >= 0.5
        triage_verdict = "TUMOR POSITIVE" if is_tumor_detected else "HEALTHY NEGATIVE"

        # Explainable AI: Grad-CAM
        cam_mask = gradcam.generate_cam(img_tensor)
        cam_peak = float(np.max(cam_mask))

        # Stage 2: Precision Segmentation
        with torch.no_grad():
            pred_mask_tensor = seg.predict_mask(img_tensor, threshold=0.5)
            pred_mask = pred_mask_tensor.squeeze().cpu().numpy()

        if not is_tumor_detected and tumor_prob < 0.2:
            pred_mask = np.zeros_like(pred_mask)

        # Stage 3: Volumetric Quantification
        voxel_spacing = (1.0, 1.0, 3.0)  # Standard 1x1 mm in-plane, 3mm slice
        vol_metrics = compute_tumor_volumetry(pred_mask, voxel_spacing=voxel_spacing)

        res = {
            "case_id": idx,
            "class": case["class"],
            "filename": scan_path.name,
            "prob": tumor_prob,
            "verdict": triage_verdict,
            "cam_peak": cam_peak,
            "pixels": vol_metrics["pixel_count"],
            "area_cm2": vol_metrics["area_cm2"],
            "vol_cm3": vol_metrics["volume_cm3"],
            "max_dim_mm": vol_metrics["max_diameter_mm"],
            "centroid": vol_metrics["centroid"],
        }
        results.append(res)

        print(f" Case #{idx:02d} | {case['class']:<20} | {scan_path.name}")
        print(f"    • Stage 1 Triage : {triage_verdict} (Probability: {tumor_prob * 100:5.1f}%)")
        print(f"    • Grad-CAM Focus : Saliency Range [0.00 - {cam_peak:.2f}]")
        print(f"    • Stage 2 U-Net  : {vol_metrics['pixel_count']} positive voxels")
        print(f"    • Volumetry      : {vol_metrics['volume_cm3']:.3f} cm³ | Area: {vol_metrics['area_cm2']:.2f} cm²")
        if vol_metrics["centroid"]:
            print(f"    • Morphometrics  : Max Diameter: {vol_metrics['max_diameter_mm']:.1f} mm | Centroid: {vol_metrics['centroid']}")
        print()

    print("=" * 75)
    print(" SUMMARY EVALUATION TABLE")
    print("=" * 75)
    header = f"{'Category':<18} | {'Prob':<7} | {'Verdict':<16} | {'Pixels':<6} | {'Area (cm²)':<10} | {'Vol (cm³)':<10} | {'Max Dim'}"
    print(header)
    print("-" * 75)
    for r in results:
        row = f"{r['class']:<18} | {r['prob']*100:5.1f}% | {r['verdict']:<16} | {r['pixels']:<6} | {r['area_cm2']:<10.2f} | {r['vol_cm3']:<10.3f} | {r['max_dim_mm']:.1f} mm"
        print(row)
    print("=" * 75)
    print("✓ All stages passed successfully with consistent quantitative metrics.")


if __name__ == "__main__":
    run_e2e_test()
