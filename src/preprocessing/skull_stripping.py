"""
Skull-Stripping Module for Brain MRI Scans.
Implements intensity thresholding, morphological filtering, and contour/connected-component
analysis to isolate intracranial contents and eliminate non-brain tissue (skull, scalp, fat, background noise).
"""

from typing import Tuple, Optional, Union
import cv2
import numpy as np


def extract_brain_mask_2d(
    image: np.ndarray,
    kernel_size: int = 5,
    open_iterations: int = 2,
    close_kernel_size: int = 15,
    erode_border_kernel_size: int = 5,
) -> np.ndarray:
    """
    Generate a binary intracranial mask for a 2D Brain MRI slice.
    
    Pipeline:
      1. Convert to grayscale (if RGB/BGR).
      2. Gaussian blur to smooth high-frequency scanner noise.
      3. Otsu thresholding to segment head tissues from dark background.
      4. Morphological opening to disconnect narrow tissue bridges between skull and cortex.
      5. Largest contour extraction (brain parenchyma).
      6. Morphological closing to fill intracranial spaces (ventricles, sulcal spaces).
      7. Minor erosion to strip residual calvarial skull edge.

    Args:
        image: 2D or 3D numpy array (H, W) or (H, W, C).
        kernel_size: Size of elliptical structuring element for opening.
        open_iterations: Number of morphological opening iterations.
        close_kernel_size: Size of structuring element for filling ventricles.
        erode_border_kernel_size: Size of kernel for skull margin stripping.

    Returns:
        Binary mask (H, W) of uint8 (0 for non-brain, 255 for brain).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Normalize to 0-255 uint8 if float
    if gray.dtype != np.uint8:
        gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = gray_norm.astype(np.uint8)

    # 1. Blur to suppress noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Otsu thresholding
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Morphological opening to detach skull ring from brain
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel, iterations=open_iterations)

    # 4. Extract external contours and select the largest area (the brain tissue)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback if no contours found: retain full image mask
        return np.ones_like(gray, dtype=np.uint8) * 255

    largest_contour = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    # 5. Morphological closing to fill internal cavities (e.g. ventricles)
    if close_kernel_size > 0:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    # 6. Erode slightly to strip outer skull rim
    if erode_border_kernel_size > 0:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_border_kernel_size, erode_border_kernel_size))
        mask = cv2.erode(mask, erode_kernel, iterations=1)

    return mask


def skull_strip_2d(
    image: np.ndarray,
    return_mask: bool = False,
    background_val: Union[int, float] = 0,
    **mask_kwargs
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Perform 2D Skull-Stripping on an MRI slice.
    
    Args:
        image: Input image (H, W) or (H, W, C).
        return_mask: Whether to return (stripped_image, binary_mask).
        background_val: Fill value for masked non-brain pixels.
        **mask_kwargs: Additional arguments for extract_brain_mask_2d.
        
    Returns:
        Stripped image, or tuple of (stripped_image, mask).
    """
    mask = extract_brain_mask_2d(image, **mask_kwargs)

    if len(image.shape) == 3:
        mask_3d = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        stripped = np.where(mask_3d == 255, image, background_val)
    else:
        stripped = np.where(mask == 255, image, background_val)

    if return_mask:
        return stripped, mask
    return stripped


def skull_strip_volume_3d(
    volume: np.ndarray,
    return_mask: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Perform slice-by-slice 3D skull stripping across axial/coronal planes of an MRI volume.
    
    Args:
        volume: 3D numpy array (H, W, D).
        return_mask: Whether to return the 3D intracranial binary mask.
        
    Returns:
        Stripped 3D volume, or (stripped_volume, 3d_mask).
    """
    stripped_vol = np.zeros_like(volume)
    mask_3d = np.zeros_like(volume, dtype=np.uint8)

    depth = volume.shape[2] if volume.ndim == 3 else volume.shape[0]
    
    for i in range(volume.shape[-1]):
        slice_2d = volume[:, :, i]
        # Skip purely zero slices
        if np.max(slice_2d) == 0:
            continue
        slice_norm = cv2.normalize(slice_2d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mask_2d = extract_brain_mask_2d(slice_norm)
        mask_3d[:, :, i] = (mask_2d == 255).astype(np.uint8)
        stripped_vol[:, :, i] = np.where(mask_2d == 255, slice_2d, 0)

    if return_mask:
        return stripped_vol, mask_3d
    return stripped_vol
