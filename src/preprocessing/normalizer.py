"""
Resampling and Normalization Module for Brain MRI Scans.
Implements:
  1. Spatial resampling to uniform target dimensions (e.g. 256x256)
     with interpolation matching (Bilinear/Cubic for images, Nearest-Neighbor for masks).
  2. Z-Score Normalization (both standard global and foreground/brain-tissue-aware).
  3. Min-Max normalization.
  4. Unified end-to-end preprocessing function.
"""

from typing import Tuple, Optional, Union
import cv2
import numpy as np
from .skull_stripping import skull_strip_2d


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Resize a 2D image scan to uniform dimensions.
    
    Args:
        image: Numpy array of shape (H, W) or (H, W, C).
        target_size: Desired (height, width) tuple.
        interpolation: OpenCV interpolation flag (default: INTER_LINEAR).
        
    Returns:
        Resized image of shape (target_size[0], target_size[1], ...).
    """
    # OpenCV expects (width, height)
    target_w, target_h = target_size[1], target_size[0]
    return cv2.resize(image, (target_w, target_h), interpolation=interpolation)


def resize_mask(
    mask: np.ndarray,
    target_size: Tuple[int, int] = (256, 256)
) -> np.ndarray:
    """
    Resize a ground-truth segmentation mask using nearest-neighbor interpolation
    to preserve discrete label values (0, 1 / 255).
    
    Args:
        mask: Numpy array (H, W).
        target_size: Desired (height, width) tuple.
        
    Returns:
        Resized mask (target_size[0], target_size[1]) with identical discrete labels.
    """
    target_w, target_h = target_size[1], target_size[0]
    return cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)


def z_score_normalize(
    image: np.ndarray,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    Standard global Z-score normalization: (x - mean) / (std + epsilon).
    Scales intensities to zero mean and unit variance across the entire image.
    
    Args:
        image: Input float or integer array.
        epsilon: Small numerical stability term.
        
    Returns:
        Normalized array of dtype np.float32.
    """
    img_float = image.astype(np.float32)
    mean = np.mean(img_float)
    std = np.std(img_float)
    return (img_float - mean) / (std + epsilon)


def foreground_z_score_normalize(
    image: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    Foreground-aware Z-score normalization (standard practice in neuroimaging).
    Computes mean and std exclusively on brain/tissue pixels to prevent black
    background from skewing distribution parameters.
    
    Args:
        image: Input image (H, W) or (H, W, C).
        brain_mask: Optional binary mask of brain tissue. If None, considers pixels > 0.
        epsilon: Numerical stability term.
        
    Returns:
        Normalized array where non-brain regions remain 0, and brain pixels are standardized.
    """
    img_float = image.astype(np.float32)
    
    if brain_mask is not None:
        fg_indices = (brain_mask > 0)
    else:
        # Default foreground: all pixels with non-zero intensity
        if img_float.ndim == 3:
            fg_indices = (np.mean(img_float, axis=-1) > 0)
        else:
            fg_indices = (img_float > 0)

    if not np.any(fg_indices):
        return np.zeros_like(img_float)

    fg_values = img_float[fg_indices]
    mean = np.mean(fg_values)
    std = np.std(fg_values)

    normalized = np.zeros_like(img_float)
    normalized[fg_indices] = (fg_values - mean) / (std + epsilon)
    return normalized


def min_max_normalize(
    image: np.ndarray,
    target_min: float = 0.0,
    target_max: float = 1.0,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    Min-Max intensity scaling to [target_min, target_max].
    """
    img_float = image.astype(np.float32)
    img_min = np.min(img_float)
    img_max = np.max(img_float)
    scaled = (img_float - img_min) / (img_max - img_min + epsilon)
    return scaled * (target_max - target_min) + target_min


def preprocess_scan(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    target_size: Tuple[int, int] = (256, 256),
    do_skull_strip: bool = True,
    norm_type: str = "z_score",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Full end-to-end preprocessing pipeline for a brain MRI scan and optional mask:
      1. Skull-stripping (optional): removes skull, scalp, non-brain tissue.
      2. Resampling: resizes image and mask to uniform dimensions (e.g. 256x256).
      3. Normalization: applies Z-score or foreground Z-score normalization.
      4. Mask binarization: guarantees clean binary {0, 1} mask representation.

    Args:
        image: Raw MRI image (H, W) or (H, W, C).
        mask: Optional ground-truth mask (H, W).
        target_size: Target (H, W) dimensions.
        do_skull_strip: Whether to apply skull stripping.
        norm_type: Normalization type ("z_score", "foreground_z_score", "min_max").

    Returns:
        Tuple of (preprocessed_image, preprocessed_mask or None).
    """
    proc_img = image.copy()
    brain_mask = None

    # 1. Skull-stripping
    if do_skull_strip:
        proc_img, brain_mask = skull_strip_2d(proc_img, return_mask=True)

    # 2. Resampling
    proc_img = resize_image(proc_img, target_size=target_size, interpolation=cv2.INTER_LINEAR)

    # 3. Normalization
    if norm_type == "foreground_z_score":
        resized_brain_mask = resize_mask(brain_mask, target_size=target_size) if brain_mask is not None else None
        proc_img = foreground_z_score_normalize(proc_img, brain_mask=resized_brain_mask)
    elif norm_type == "min_max":
        proc_img = min_max_normalize(proc_img)
    elif norm_type == "z_score":
        proc_img = z_score_normalize(proc_img)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}")

    # Process mask if present
    proc_mask = None
    if mask is not None:
        # Resize using nearest neighbor
        resized_m = resize_mask(mask, target_size=target_size)
        # Binarize: in this dataset, tumor is 255, background is 0 or 3
        proc_mask = (resized_m > 127).astype(np.float32)

    return proc_img, proc_mask
