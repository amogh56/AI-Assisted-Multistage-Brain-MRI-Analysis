"""
Dual Transforms and Augmentations for Brain MRI and Segmentation Masks.
Ensures spatial augmentations (flips, rotations) are applied identically to
both the input MRI scan and the target segmentation mask.
"""

import random
from typing import Tuple, Optional
import numpy as np
import torch


class ComposeDual:
    """Compose multiple dual transforms sequentially."""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomHorizontalFlipDual:
    """Randomly flips image and mask horizontally with probability p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if random.random() < self.p:
            image = np.fliplr(image).copy()
            if mask is not None:
                mask = np.fliplr(mask).copy()
        return image, mask


class RandomVerticalFlipDual:
    """Randomly flips image and mask vertically with probability p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if random.random() < self.p:
            image = np.flipud(image).copy()
            if mask is not None:
                mask = np.flipud(mask).copy()
        return image, mask


class RandomRotate90Dual:
    """Randomly rotates image and mask by 90, 180, or 270 degrees with probability p."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if random.random() < self.p:
            k = random.choice([1, 2, 3])
            image = np.rot90(image, k, (0, 1)).copy()
            if mask is not None:
                mask = np.rot90(mask, k, (0, 1)).copy()
        return image, mask


class ToTensorDual:
    """
    Converts numpy arrays to PyTorch Tensors.
    Converts image (H, W) or (H, W, C) -> (C, H, W) of float32.
    Converts mask (H, W) -> (1, H, W) of float32.
    """
    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Image
        if image.ndim == 2:
            img_tensor = torch.from_numpy(image).unsqueeze(0).float()
        elif image.ndim == 3:
            # (H, W, C) -> (C, H, W)
            img_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        else:
            raise ValueError(f"Unsupported image dimensions: {image.shape}")

        # Mask
        mask_tensor = None
        if mask is not None:
            if mask.ndim == 2:
                mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
            elif mask.ndim == 3 and mask.shape[2] == 1:
                mask_tensor = torch.from_numpy(mask[:, :, 0]).unsqueeze(0).float()
            else:
                mask_tensor = torch.from_numpy(mask).float()

        return img_tensor, mask_tensor
