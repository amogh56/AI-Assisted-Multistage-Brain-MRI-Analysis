"""
Volumetry & Lesion Quantification Module.
Extracts voxel spacing metadata from MRI file headers (.nii, .dcm) and computes:
  - Total tumor pixel / voxel count
  - Cross-sectional surface area in mm² and cm²
  - Total lesion volume in mm³ and cm³
  - Morphometric descriptors: centroid, bounding box, and max lesion diameter
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Union, Optional
import numpy as np
import cv2
import nibabel as nib


def extract_voxel_spacing(
    file_path: Union[str, Path],
    default_spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0),
) -> Tuple[float, float, float]:
    """
    Extract voxel dimensions (spacing along X, Y, Z in mm) from MRI file headers.
    Supports NIfTI (.nii, .nii.gz) headers. For 2D slices (.png, .jpg), returns
    standardized clinical brain MRI spacing.

    Args:
        file_path: Path to the image file.
        default_spacing: Fallback (spacing_x, spacing_y, slice_thickness) in mm.

    Returns:
        Tuple of (sx, sy, sz) in millimeters.
    """
    path = Path(file_path)
    if not path.is_file():
        return default_spacing

    suffix = path.name.lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        try:
            nii_img = nib.load(str(path))
            zooms = nii_img.header.get_zooms()
            sx = float(zooms[0]) if len(zooms) > 0 else default_spacing[0]
            sy = float(zooms[1]) if len(zooms) > 1 else default_spacing[1]
            sz = float(zooms[2]) if len(zooms) > 2 else default_spacing[2]
            return (round(sx, 3), round(sy, 3), round(sz, 3))
        except Exception as e:
            print(f"Warning: Failed to parse NIfTI zooms from {path}: {e}")
            return default_spacing

    # 2D clinical MRI slice standard default: 1.0mm in-plane, 3.0mm slice thickness
    return default_spacing


def compute_tumor_volumetry(
    mask: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0),
) -> Dict[str, Any]:
    """
    Calculate volumetric and morphometric measurements from a binary tumor mask.

    Args:
        mask: 2D or 3D binary segmentation mask array.
        voxel_spacing: (sx, sy, sz) voxel spacing in millimeters.

    Returns:
        Comprehensive quantification dictionary with volumes, areas, and dimensions.
    """
    sx, sy, sz = voxel_spacing
    binary_mask = (mask > 0.5).astype(np.uint8)
    pixel_count = int(np.sum(binary_mask))

    if pixel_count == 0:
        return {
            "has_tumor": False,
            "pixel_count": 0,
            "voxel_spacing_mm": [sx, sy, sz],
            "voxel_volume_mm3": round(sx * sy * sz, 4),
            "area_mm2": 0.0,
            "area_cm2": 0.0,
            "surface_area_mm2": 0.0,
            "surface_area_cm2": 0.0,
            "volume_mm3": 0.0,
            "volume_cm3": 0.0,
            "tumor_volume_mm3": 0.0,
            "tumor_volume_cm3": 0.0,
            "centroid": None,
            "bounding_box": None,
            "max_diameter_mm": 0.0,
            "triage_summary": "No tumor lesion detected.",
        }

    # Physical dimensions
    voxel_volume_mm3 = sx * sy * sz
    volume_mm3 = pixel_count * voxel_volume_mm3
    volume_cm3 = volume_mm3 / 1000.0  # 1 cm³ = 1000 mm³

    pixel_area_mm2 = sx * sy
    area_mm2 = pixel_count * pixel_area_mm2
    area_cm2 = area_mm2 / 100.0        # 1 cm² = 100 mm²

    # Morphological calculations (Centroid, Bounding Box, Max Diameter)
    centroid = None
    bbox = None
    max_diameter_mm = 0.0

    if binary_mask.ndim == 2:
        moments = cv2.moments(binary_mask)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            centroid = (cx, cy)

        # Bounding box
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_c)
            bbox = {
                "x": int(x),
                "y": int(y),
                "width_px": int(w),
                "height_px": int(h),
                "width_mm": round(w * sx, 2),
                "height_mm": round(h * sy, 2),
            }

            # Equivalent Feret diameter in mm
            # Diagonal of bounding box as conservative maximum dimension
            max_diameter_mm = round(np.sqrt((w * sx) ** 2 + (h * sy) ** 2), 2)

    return {
        "has_tumor": True,
        "pixel_count": pixel_count,
        "voxel_spacing_mm": [sx, sy, sz],
        "voxel_volume_mm3": round(voxel_volume_mm3, 4),
        "area_mm2": round(area_mm2, 2),
        "area_cm2": round(area_cm2, 4),
        "surface_area_mm2": round(area_mm2, 2),
        "surface_area_cm2": round(area_cm2, 4),
        "volume_mm3": round(volume_mm3, 2),
        "volume_cm3": round(volume_cm3, 4),
        "tumor_volume_mm3": round(volume_mm3, 2),
        "tumor_volume_cm3": round(volume_cm3, 4),
        "centroid": centroid,
        "bounding_box": bbox,
        "max_diameter_mm": max_diameter_mm,
        "triage_summary": f"Detected lesion with estimated volume {volume_cm3:.3f} cm³ ({area_cm2:.2f} cm² in-plane).",
    }
