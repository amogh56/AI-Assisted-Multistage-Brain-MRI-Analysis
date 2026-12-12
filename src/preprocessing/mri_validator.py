"""
Brain MRI Scan Quality and Validity Verification Module (Stage 1 Quality Check).
Validates that an uploaded image is a genuine cranial Brain MRI scan before processing.
Rejects:
  - Screenshots (UI windows, code editors, text documents)
  - Color photographs (nature, pets, people, wallpapers)
  - Non-brain medical scans (kidney, chest X-ray, abdomen, ultrasound, knee, spine)
  - Blank, corrupted, or synthetic non-cranial images
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import cv2
import numpy as np
import torch
import torchvision.models as models

import config


_OOD_PROFILE_PATH = config.CHECKPOINT_DIR / "brain_ood_profile.npz"
_IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_ood_cache: Dict[str, Any] = {
    "loaded": False,
    "available": False,
    "extractor": None,
    "device": None,
    "mu": None,
    "inv_cov": None,
    "centers": None,
}


def _load_brain_ood_gate() -> bool:
    """Lazily load ResNet-18 feature extractor and Brain MRI OOD statistics."""
    if _ood_cache["loaded"]:
        return bool(_ood_cache["available"])

    _ood_cache["loaded"] = True
    if not _OOD_PROFILE_PATH.is_file():
        return False

    try:
        device = config.DEVICE
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        extractor = torch.nn.Sequential(*list(base.children())[:-1]).to(device).eval()

        data = np.load(str(_OOD_PROFILE_PATH))
        _ood_cache["extractor"] = extractor
        _ood_cache["device"] = device
        _ood_cache["mu"] = torch.from_numpy(data["mu"]).to(device)
        _ood_cache["inv_cov"] = torch.from_numpy(data["inv_cov"]).to(device)
        _ood_cache["centers"] = torch.from_numpy(data["centers"]).to(device)
        _ood_cache["available"] = True
        return True
    except Exception:
        _ood_cache["available"] = False
        return False


def _score_brain_manifold(gray: np.ndarray) -> Optional[Tuple[float, float]]:
    """Compute (max_cosine_similarity, mahalanobis_distance) vs. Brain MRI manifold."""
    if not _load_brain_ood_gate():
        return None

    device = _ood_cache["device"]
    extractor = _ood_cache["extractor"]

    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
    mean = _IM_MEAN.to(device)
    std = _IM_STD.to(device)
    t = (t - mean) / std

    with torch.no_grad():
        feat = extractor(t).flatten()

    feat_n = feat / (torch.norm(feat) + 1e-12)
    cos_sim = float(torch.max(_ood_cache["centers"] @ feat_n).item())

    diff = feat - _ood_cache["mu"]
    maha_sq = torch.sum((diff @ _ood_cache["inv_cov"]) * diff)
    maha_dist = float(torch.sqrt(torch.clamp(maha_sq, min=0.0)).item())
    return cos_sim, maha_dist


def validate_brain_mri(
    image: np.ndarray,
    strict: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Performs Stage 1 Quality and Anatomical Brain-Only Verification.

    Args:
        image: Input image (grayscale or RGB/BGR).
        strict: If True, enforces full Brain-MRI OOD manifold checks.

    Returns:
        (is_valid: bool, message: str, diagnostics: dict)
    """
    diag: Dict[str, Any] = {}

    if image is None or image.size == 0:
        return False, "Empty or corrupted image file.", {}

    h, w = image.shape[:2]
    if h < 64 or w < 64:
        return False, f"Image resolution too small ({w}x{h}). Minimum required: 64x64.", {}

    # 1. Color Saturation Check (MRIs are monochrome radiological scans)
    if image.ndim == 3 and image.shape[2] >= 3:
        b = image[:, :, 0].astype(np.float32)
        g = image[:, :, 1].astype(np.float32)
        r = image[:, :, 2].astype(np.float32)
        channel_diff = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0
        mean_color_diff = float(np.mean(channel_diff))
        colored_pixel_ratio = float(np.sum(channel_diff > 30.0) / channel_diff.size)
        diag["mean_color_diff"] = round(mean_color_diff, 2)
        diag["colored_pixel_ratio"] = round(colored_pixel_ratio, 4)

        if mean_color_diff > 12.0 or colored_pixel_ratio > 0.06:
            return (
                False,
                f"Image rejected: Detected color photograph or screenshot (chromatic variance: {mean_color_diff:.1f}, colored pixels: {colored_pixel_ratio*100:.1f}%). Brain MRI scans are monochrome radiological scans.",
                diag,
            )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Normalize to 0-255 uint8 for consistent morphological auditing
    if gray.dtype != np.uint8:
        gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = gray_norm.astype(np.uint8)

    # 2. Border & Corner Air Check (Cranial MRI scans sit inside a dark scanner FOV)
    corner_h = max(3, int(h * 0.06))
    corner_w = max(3, int(w * 0.06))
    c_tl = gray[0:corner_h, 0:corner_w]
    c_tr = gray[0:corner_h, w - corner_w:w]
    c_bl = gray[h - corner_h:h, 0:corner_w]
    c_br = gray[h - corner_h:h, w - corner_w:w]

    corners = np.concatenate([c_tl.flatten(), c_tr.flatten(), c_bl.flatten(), c_br.flatten()])
    corner_mean = float(np.mean(corners))
    diag["corner_mean_intensity"] = round(corner_mean, 2)

    if corner_mean > 80.0:
        return (
            False,
            f"Image rejected: Non-MRI background detected. Corners contain bright background (intensity: {corner_mean:.1f}/255). Brain MRI scans require dark scanner air borders.",
            diag,
        )

    # 3. Intracranial Head Contour & Geometry Check
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return False, "Image rejected: No anatomical intracranial tissue contour found.", diag

    largest_c = max(contours, key=cv2.contourArea)
    head_area = cv2.contourArea(largest_c)
    total_area = float(h * w)
    head_ratio = head_area / total_area
    diag["head_coverage_ratio"] = round(head_ratio, 3)

    if head_ratio < 0.015:
        return (
            False,
            f"Image rejected: Insufficient cranial tissue detected (coverage: {head_ratio*100:.1f}%).",
            diag,
        )

    if head_ratio > 0.94:
        return (
            False,
            f"Image rejected: Image is completely filled rectangular content ({head_ratio*100:.1f}%), characteristic of desktop screenshots or wallpapers rather than brain MRI scans.",
            diag,
        )

    bx, by, bw, bh = cv2.boundingRect(largest_c)
    aspect_ratio = float(bw) / float(bh)
    diag["head_aspect_ratio"] = round(aspect_ratio, 2)

    if aspect_ratio < 0.35 or aspect_ratio > 2.50:
        return (
            False,
            f"Image rejected: Detected abnormal non-cranial aspect ratio ({aspect_ratio:.2f}).",
            diag,
        )

    hull = cv2.convexHull(largest_c)
    hull_area = cv2.contourArea(hull)
    solidity = float(head_area) / (hull_area + 1e-6)
    diag["head_solidity"] = round(solidity, 3)

    if solidity < 0.25:
        return (
            False,
            f"Image rejected: Fragmented non-anatomical contour (solidity: {solidity:.2f}). Expected cohesive intracranial skull contour.",
            diag,
        )

    # 4. Deep Brain-Only Anatomy Manifold Verification (rejects Kidney, Chest, Abdomen, Knee, Non-Brain scans)
    if strict:
        scores = _score_brain_manifold(gray)
        if scores is not None:
            cos_sim, maha_dist = scores
            diag["brain_cosine_similarity"] = round(cos_sim, 4)
            diag["brain_mahalanobis_distance"] = round(maha_dist, 2)

            is_ood = (
                cos_sim < 0.76
                or maha_dist > 16.2
                or (cos_sim < 0.82 and maha_dist > 13.5)
            )
            if is_ood:
                return (
                    False,
                    (
                        f"Image rejected: Scan does not match Brain MRI anatomy "
                        f"(brain similarity: {cos_sim*100:.1f}%, OOD distance: {maha_dist:.1f}). "
                        f"Non-brain organs (e.g., kidney, abdomen, chest, spine) are not supported."
                    ),
                    diag,
                )

    return True, "Valid Brain MRI scan verified.", diag
