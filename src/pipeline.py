"""
AI-Assisted Multistage Brain MRI Analysis System Pipeline.
Direct implementation of the 6-stage workflow defined in the project synopsis:

  Stage 1: Data Ingestion and Preprocessing
           - Skull stripping (Otsu thresholding + morphological opening/closing)
           - Resizing to standardized 256x256 dimensions
           - Z-score intensity normalization
           - Data augmentation

  Stage 2: Tumor Detection and Triage
           - CNN Model (ResNet-18)
           - Output: Tumor / No Tumor verdict & prediction confidence score
           - Suspicious scans passed to segmentation stage; healthy scans bypassed

  Stage 3: Precision Tumor Segmentation
           - 2D U-Net Model with encoder-decoder hierarchy & skip connections
           - Produces pixel-level segmentation mask separating tumor from healthy tissue

  Stage 4: Quantitative Tumor Volumetry
           - Voxel Volume = Δx × Δy × Δz (mm³)
           - Tumor Volume = Number of Tumor Voxels × Voxel Volume (converted to cm³)
           - Computes cross-sectional area (cm²), centroid (Cx, Cy), and max caliper diameter (mm)

  Stage 5: Explainable Visualization
           - Grad-CAM attention heatmap generated from CNN final conv layer
           - Overlaid on original anatomical scan for clinician validation

  Stage 6: Interactive Clinical Workstation & Multi-Viewport Dashboard
           - Full-Stack integration via FastAPI backend and Streamlit / Web frontends
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Union, Optional
import cv2
import numpy as np
import torch

import config
from src.preprocessing.normalizer import preprocess_scan
from src.preprocessing.mri_validator import validate_brain_mri
from src.models.triage_classifier import build_triage_model
from src.models.unet import build_segmentation_model
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.quantification.volumetry import extract_voxel_spacing, compute_tumor_volumetry


class MultistageBrainMRIPipeline:
    """
    Unified 6-Stage Brain MRI Deep Learning Pipeline matching Project Synopsis.
    """

    def __init__(
        self,
        triage_checkpoint: Union[str, Path] = config.BEST_TRIAGE_MODEL_PATH,
        seg_checkpoint: Union[str, Path] = config.BEST_SEGMENTATION_MODEL_PATH,
        multiclass_checkpoint: Union[str, Path] = config.BEST_MULTICLASS_MODEL_PATH,
        device: Optional[torch.device] = None,
    ):
        self.device = device or config.DEVICE
        self.triage_checkpoint = Path(triage_checkpoint)
        self.seg_checkpoint = Path(seg_checkpoint)
        self.multiclass_checkpoint = Path(multiclass_checkpoint)

        # Models will be lazily loaded
        self.triage_model = None
        self.seg_model = None
        self.multiclass_model = None
        self.gradcam = None

    def load_models(self):
        """Load trained neural network checkpoints onto target device."""
        if self.triage_model is None:
            triage = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
            if self.triage_checkpoint.is_file():
                ckpt = torch.load(self.triage_checkpoint, map_location=self.device)
                triage.load_state_dict(ckpt["model_state_dict"])
            triage.to(self.device).eval()
            self.triage_model = triage

            # Attach Grad-CAM to layer4 of ResNet-18
            self.gradcam = GradCAM(model=triage, target_layer=triage.model.layer4[-1])

        if self.seg_model is None:
            seg = build_segmentation_model(model_name="unet", in_channels=1, out_channels=1)
            if self.seg_checkpoint.is_file():
                ckpt = torch.load(self.seg_checkpoint, map_location=self.device)
                seg.load_state_dict(ckpt["model_state_dict"])
            seg.to(self.device).eval()
            self.seg_model = seg

        if self.multiclass_model is None and self.multiclass_checkpoint.is_file():
            multi = build_triage_model(
                backbone="resnet18",
                pretrained=False,
                in_channels=1,
                num_classes=len(config.CLASSIFICATION_CLASSES),
            )
            ckpt = torch.load(self.multiclass_checkpoint, map_location=self.device)
            multi.load_state_dict(ckpt["model_state_dict"])
            multi.to(self.device).eval()
            self.multiclass_model = multi

    # =========================================================================
    # Stage 1: Data Ingestion and Preprocessing
    # =========================================================================
    def stage_1_preprocessing(
        self,
        raw_image: np.ndarray,
        do_skull_strip: bool = True,
        target_size: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE,
    ) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """
        Stage 1: Preprocesses raw brain MRI scan.
          - Skull stripping via Otsu thresholding + morphology
          - Resizing to standardized 256x256 dimensions
          - Foreground Z-score intensity normalization
        """
        # A) Standard skull-stripped scan for segmentation & display
        proc_img, _ = preprocess_scan(
            image=raw_image,
            mask=None,
            target_size=target_size,
            do_skull_strip=do_skull_strip,
            norm_type="z_score",
        )
        img_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).float().to(self.device)

        # B) Unstripped scan for dural/cranial triage feature preservation
        proc_cls_img, _ = preprocess_scan(
            image=raw_image,
            mask=None,
            target_size=target_size,
            do_skull_strip=False,
            norm_type="z_score",
        )
        img_tensor_cls = torch.from_numpy(proc_cls_img).unsqueeze(0).unsqueeze(0).float().to(self.device)

        return proc_img, img_tensor, img_tensor_cls

    # =========================================================================
    # Stage 2: Tumor Detection and Triage
    # =========================================================================
    def stage_2_detection_and_triage(
        self,
        img_tensor_cls: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Stage 2: Analyzes scan with CNN to detect tumor presence.
        Returns:
          - Tumor / No Tumor verdict
          - Prediction confidence
          - Suspicion flag to gate segmentation
        """
        self.load_models()
        with torch.no_grad():
            tumor_prob = float(self.triage_model.predict_proba(img_tensor_cls).item())

        is_tumor = bool(tumor_prob >= threshold)
        verdict = "Tumor" if is_tumor else "No Tumor"
        conf_pct = round(tumor_prob * 100, 2)

        return {
            "result": verdict,
            "confidence_percent": conf_pct,
            "confidence_score": round(tumor_prob, 4),
            "is_suspicious": is_tumor,
            "decision": "TUMOR DETECTED (POSITIVE)" if is_tumor else "NO TUMOR (HEALTHY)",
            "model_architecture": "CNN (ResNet-18)",
        }

    # =========================================================================
    # Stage 3: Precision Tumor Segmentation
    # =========================================================================
    def stage_3_precision_segmentation(
        self,
        img_tensor: torch.Tensor,
        is_suspicious: bool = True,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Stage 3: Employs 2D U-Net to segment exact tumor region.
        Produces pixel-level binary mask separating tumor pixels from healthy tissue.
        If triage predicted No Tumor, bypasses segmentation to eliminate false positives.
        """
        if not is_suspicious:
            return np.zeros(config.DEFAULT_IMAGE_SIZE, dtype=np.uint8)

        self.load_models()
        with torch.no_grad():
            mask_tensor = self.seg_model.predict_mask(img_tensor, threshold=threshold)
            pred_mask = mask_tensor.squeeze().cpu().numpy().astype(np.uint8)
        return pred_mask

    # =========================================================================
    # Stage 4: Quantitative Tumor Volumetry
    # =========================================================================
    def stage_4_quantitative_volumetry(
        self,
        mask: np.ndarray,
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0),
    ) -> Dict[str, Any]:
        """
        Stage 4: Converts segmentation mask into quantitative physical volume.
          Voxel Volume = Δx × Δy × Δz
          Tumor Volume = Number of Tumor Voxels × Voxel Volume (converted to cm³)
        """
        metrics = compute_tumor_volumetry(mask, voxel_spacing=voxel_spacing)
        return metrics

    # =========================================================================
    # Stage 5: Explainable Visualization (Grad-CAM)
    # =========================================================================
    def stage_5_explainable_visualization(
        self,
        proc_img: np.ndarray,
        img_tensor: torch.Tensor,
        alpha: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage 5: Generates Grad-CAM visual attention heatmap overlaid on the anatomical scan.
        """
        self.load_models()
        cam_mask = self.gradcam.generate_cam(img_tensor)
        cam_rgb, overlay_rgb = overlay_cam_on_image(image=proc_img, cam_mask=cam_mask, alpha=alpha)
        return cam_mask, overlay_rgb

    # =========================================================================
    # Stage 6: Combined Visual Report & End-to-End Execution
    # =========================================================================
    def analyze_scan(
        self,
        raw_image: np.ndarray,
        filename: str = "scan.png",
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0),
        do_skull_strip: bool = True,
        triage_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Executes complete 6-stage analysis matching synopsis requirements.
        Performs Stage 1 Quality Check to reject non-radiological photos and screenshots.
        """
        # Stage 1: Quality Check & Anatomical Validation
        is_valid, val_msg, val_diag = validate_brain_mri(raw_image)
        if not is_valid:
            norm_raw = raw_image.copy() if raw_image is not None else np.zeros(config.DEFAULT_IMAGE_SIZE, dtype=np.uint8)
            if norm_raw.ndim == 3:
                raw_rgb = cv2.cvtColor(norm_raw, cv2.COLOR_BGR2RGB)
            else:
                raw_rgb = cv2.cvtColor(norm_raw, cv2.COLOR_GRAY2RGB)

            return {
                "filename": filename,
                "is_valid_mri": False,
                "quality_check_error": val_msg,
                "tumor_detection_result": "Invalid Input (Not a Brain MRI)",
                "prediction_confidence": 0.0,
                "prediction_confidence_str": "N/A",
                "tumor_volume": "0.0000 cm³",
                "tumor_volume_cm3": 0.0,
                "voxel_volume": "0.000 mm³",
                "volumetry": {
                    "has_tumor": False,
                    "pixel_count": 0,
                    "volume_cm3": 0.0,
                    "tumor_volume_cm3": 0.0,
                    "volume_mm3": 0.0,
                    "surface_area_cm2": 0.0,
                    "area_cm2": 0.0,
                    "surface_area_mm2": 0.0,
                    "area_mm2": 0.0,
                    "centroid": None,
                    "bounding_box": None,
                    "max_diameter_mm": 0.0,
                    "voxel_dimensions_mm": list(voxel_spacing),
                    "voxel_volume_mm3": float(voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]),
                },
                "triage": {
                    "result": "Invalid Input (Not a Brain MRI)",
                    "confidence_percent": 0.0,
                    "confidence_score": 0.0,
                    "is_suspicious": False,
                    "decision": f"REJECTED: {val_msg}",
                    "model_architecture": "Radiological Quality Gate (Stage 1)",
                },
                "classification": {
                    "predicted_subtype": "Invalid Input (Not a Brain MRI)",
                    "subtype_confidence": 0.0,
                },
                "stage_breakdown": {
                    "stage_1_preprocessing": {
                        "is_valid_mri": False,
                        "status": "Rejected by Stage 1 Quality Check",
                        "reason": val_msg,
                        "diagnostics": val_diag,
                    }
                },
                "images_np": {
                    "raw": raw_image,
                    "gradcam": raw_rgb,
                    "mask": np.zeros(config.DEFAULT_IMAGE_SIZE, dtype=np.uint8),
                    "overlay": raw_rgb,
                },
            }

        # Stage 1 Preprocessing
        proc_img, img_tensor, img_tensor_cls = self.stage_1_preprocessing(
            raw_image=raw_image,
            do_skull_strip=do_skull_strip,
        )

        # Stage 2
        triage_info = self.stage_2_detection_and_triage(
            img_tensor_cls=img_tensor_cls,
            threshold=triage_threshold,
        )

        # Stage 3
        pred_mask = self.stage_3_precision_segmentation(
            img_tensor=img_tensor,
            is_suspicious=triage_info["is_suspicious"],
        )

        # Stage 4
        vol_metrics = self.stage_4_quantitative_volumetry(
            mask=pred_mask,
            voxel_spacing=voxel_spacing,
        )

        # Stage 5
        cam_mask, gradcam_overlay = self.stage_5_explainable_visualization(
            proc_img=proc_img,
            img_tensor=img_tensor,
        )

        # Construct Stage 6 Quantified Lesion Overlay
        norm_img = ((proc_img - proc_img.min()) / (proc_img.max() - proc_img.min() + 1e-8) * 255).astype(np.uint8)
        seg_overlay = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
        if vol_metrics["has_tumor"]:
            seg_overlay[pred_mask > 0.5] = [255, 40, 40]
            bb = vol_metrics.get("bounding_box")
            if bb:
                cv2.rectangle(
                    seg_overlay,
                    (bb["x"], bb["y"]),
                    (bb["x"] + bb["width_px"], bb["y"] + bb["height_px"]),
                    (40, 255, 40),
                    2,
                )
            c = vol_metrics.get("centroid")
            if c:
                cv2.circle(seg_overlay, c, 4, (255, 255, 0), -1)

        # Multi-class Subtype (Glioma, Meningioma, Pituitary, No Tumor)
        subtype_info = None
        if self.multiclass_model is not None:
            with torch.no_grad():
                m_probs = self.multiclass_model.predict_proba(img_tensor_cls)[0].cpu().numpy()
            tumor_classes = [c for c in config.CLASSIFICATION_CLASSES if c != "notumor"]
            tumor_indices = [config.CLASSIFICATION_CLASSES.index(c) for c in tumor_classes]

            if triage_info["is_suspicious"]:
                sub_probs = m_probs[tumor_indices]
                norm_sub_probs = sub_probs / (np.sum(sub_probs) + 1e-8)
                best_sub_idx = int(np.argmax(norm_sub_probs))
                clean_name = tumor_classes[best_sub_idx].capitalize()
                conf = round(float(norm_sub_probs[best_sub_idx]) * 100, 2)
            else:
                clean_name = "No Tumor"
                notumor_idx = config.CLASSIFICATION_CLASSES.index("notumor")
                conf = round(float(m_probs[notumor_idx]) * 100, 2)

            subtype_info = {
                "predicted_subtype": clean_name,
                "subtype_confidence": conf,
            }

        return {
            "filename": filename,
            "is_valid_mri": True,
            "tumor_detection_result": triage_info["result"],
            "prediction_confidence": triage_info["confidence_percent"],
            "prediction_confidence_str": f"{triage_info['confidence_percent']:.2f}%",
            "tumor_volume": f"{vol_metrics['tumor_volume_cm3']:.4f} cm³",
            "tumor_volume_cm3": vol_metrics["tumor_volume_cm3"],
            "voxel_volume": f"{vol_metrics['voxel_volume_mm3']:.3f} mm³",
            "volumetry": vol_metrics,
            "triage": triage_info,
            "classification": subtype_info,
            "images_np": {
                "raw": raw_image,
                "gradcam": gradcam_overlay,
                "mask": pred_mask * 255,
                "overlay": seg_overlay,
            },
        }
