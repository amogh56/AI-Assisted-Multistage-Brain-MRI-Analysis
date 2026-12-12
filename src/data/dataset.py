"""
PyTorch Dataset and DataLoader Configurations for Brain MRI Scans.
Provides:
  1. BrainTumorSegmentationDataset: Paired 2D MRI scans and ground-truth tumor masks.
  2. BrainTumorClassificationDataset: Labeled 2D MRI scans across tumor categories.
  3. Factory functions to generate stratified/split DataLoaders with custom batch size and workers.
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from ..preprocessing.normalizer import preprocess_scan
from .transforms import ComposeDual, ToTensorDual, RandomHorizontalFlipDual, RandomVerticalFlipDual, RandomRotate90Dual


class BrainTumorSegmentationDataset(Dataset):
    """
    Custom PyTorch Dataset for Brain Tumor MRI Segmentation.
    Loads paired MRI slices and corresponding binary/multiclass ground-truth masks.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        classes: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (256, 256),
        do_skull_strip: bool = True,
        norm_type: str = "z_score",
        as_grayscale: bool = True,
        transform: Optional[Any] = None,
        file_pairs: Optional[List[Tuple[Path, Path, str]]] = None,
    ):
        """
        Args:
            root_dir: Path to DATASET/Segmentation.
            classes: Optional subset of subdirectories to include (e.g. ['Glioma']).
            target_size: Uniform target dimensions (H, W).
            do_skull_strip: Whether to apply skull-stripping.
            norm_type: Normalization method ('z_score', 'foreground_z_score', 'min_max').
            as_grayscale: If True, loads scans as single-channel grayscale (1, H, W).
            transform: ComposeDual transformation pipeline.
            file_pairs: Pre-filtered list of (image_path, mask_path, class_name) tuples (for train/val/test splits).
        """
        self.root_dir = Path(root_dir)
        self.target_size = target_size
        self.do_skull_strip = do_skull_strip
        self.norm_type = norm_type
        self.as_grayscale = as_grayscale
        self.transform = transform if transform is not None else ToTensorDual()

        if file_pairs is not None:
            self.samples = file_pairs
        else:
            self.samples = self._load_samples(classes)

    def _load_samples(self, classes: Optional[List[str]]) -> List[Tuple[Path, Path, str]]:
        samples = []
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Segmentation root directory not found: {self.root_dir}")

        target_classes = classes or [d.name for d in self.root_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]

        for cls_name in target_classes:
            cls_dir = self.root_dir / cls_name
            if not cls_dir.is_dir():
                continue

            all_pngs = sorted(list(cls_dir.glob("*.png")))
            scans = [p for p in all_pngs if not p.name.endswith("_mask.png")]

            for scan_path in scans:
                mask_path = scan_path.with_name(scan_path.stem + "_mask.png")
                if mask_path.is_file():
                    samples.append((scan_path, mask_path, cls_name))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path, class_name = self.samples[idx]

        # 1. Load scan
        if self.as_grayscale:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        if raw_img is None:
            raise ValueError(f"Failed to read image at {img_path}")

        # 2. Load mask
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if raw_mask is None:
            raise ValueError(f"Failed to read mask at {mask_path}")

        # 3. Preprocess (skull-strip, resize, normalize, binarize mask)
        proc_img, proc_mask = preprocess_scan(
            image=raw_img,
            mask=raw_mask,
            target_size=self.target_size,
            do_skull_strip=self.do_skull_strip,
            norm_type=self.norm_type,
        )

        # 4. Augment and convert to tensor
        img_tensor, mask_tensor = self.transform(proc_img, proc_mask)

        return {
            "image": img_tensor,           # Shape: (1, H, W) or (3, H, W), float32
            "mask": mask_tensor,           # Shape: (1, H, W), float32 {0.0, 1.0}
            "class_name": class_name,
            "image_path": str(img_path),
            "mask_path": str(mask_path),
        }


class BrainTumorClassificationDataset(Dataset):
    """
    Custom PyTorch Dataset for Brain Tumor MRI Classification (4 classes: glioma, meningioma, notumor, pituitary).
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        target_size: Tuple[int, int] = (256, 256),
        do_skull_strip: bool = True,
        norm_type: str = "z_score",
        as_grayscale: bool = True,
        transform: Optional[Any] = None,
    ):
        self.root_dir = Path(root_dir)
        self.target_size = target_size
        self.do_skull_strip = do_skull_strip
        self.norm_type = norm_type
        self.as_grayscale = as_grayscale
        self.transform = transform if transform is not None else ToTensorDual()

        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Tuple[Path, int]]:
        samples = []
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            for p in sorted(cls_dir.glob("*")):
                if p.is_file() and not p.name.startswith("."):
                    samples.append((p, self.class_to_idx[cls_name]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, label_idx = self.samples[idx]

        if self.as_grayscale:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        if raw_img is None:
            raise ValueError(f"Failed to read image at {img_path}")

        proc_img, _ = preprocess_scan(
            image=raw_img,
            mask=None,
            target_size=self.target_size,
            do_skull_strip=self.do_skull_strip,
            norm_type=self.norm_type,
        )

        img_tensor, _ = self.transform(proc_img, None)

        return {
            "image": img_tensor,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "class_name": self.classes[label_idx],
            "image_path": str(img_path),
        }


class BrainTumorBinaryTriageDataset(Dataset):
    """
    Binary Triage Dataset for Stage 1 Tumor Detection.
    Maps tumor classes ('glioma', 'meningioma', 'pituitary') -> 1.0 (Tumor Present)
    Maps healthy class ('notumor') -> 0.0 (No Tumor)
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        target_size: Tuple[int, int] = (256, 256),
        do_skull_strip: bool = True,
        norm_type: str = "z_score",
        as_grayscale: bool = True,
        transform: Optional[Any] = None,
        samples: Optional[List[Tuple[Path, float, str]]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.target_size = target_size
        self.do_skull_strip = do_skull_strip
        self.norm_type = norm_type
        self.as_grayscale = as_grayscale
        self.transform = transform if transform is not None else ToTensorDual()

        if samples is not None:
            self.samples = samples
        else:
            self.samples = self._load_samples()

    def _load_samples(self) -> List[Tuple[Path, float, str]]:
        samples = []
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {self.root_dir}")

        for cat_dir in sorted(self.root_dir.iterdir()):
            if not cat_dir.is_dir() or cat_dir.name.startswith("."):
                continue
            cat_name = cat_dir.name.lower()
            binary_label = 0.0 if "notumor" in cat_name else 1.0

            for p in sorted(cat_dir.glob("*")):
                if p.is_file() and not p.name.startswith("."):
                    samples.append((p, binary_label, cat_name))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, binary_label, cat_name = self.samples[idx]

        if self.as_grayscale:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        if raw_img is None:
            raise ValueError(f"Failed to read image at {img_path}")

        proc_img, _ = preprocess_scan(
            image=raw_img,
            mask=None,
            target_size=self.target_size,
            do_skull_strip=self.do_skull_strip,
            norm_type=self.norm_type,
        )

        img_tensor, _ = self.transform(proc_img, None)

        return {
            "image": img_tensor,                                    # (1, H, W), float32
            "label": torch.tensor(binary_label, dtype=torch.float32),# Scalar 0.0 or 1.0
            "class_name": cat_name,
            "image_path": str(img_path),
        }


def create_triage_dataloaders(
    train_dir: Union[str, Path],
    val_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    target_size: Tuple[int, int] = (256, 256),
    do_skull_strip: bool = True,
    norm_type: str = "z_score",
    as_grayscale: bool = True,
    val_split_from_train: float = 0.15,
    num_workers: int = 2,
    random_seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Creates Training and Validation DataLoaders for Stage 1 Binary Triage.
    """
    train_path = Path(train_dir)
    full_train_ds = BrainTumorBinaryTriageDataset(
        root_dir=train_path,
        target_size=target_size,
        do_skull_strip=do_skull_strip,
        norm_type=norm_type,
        as_grayscale=as_grayscale,
    )
    all_train_samples = full_train_ds.samples

    if val_dir is not None and Path(val_dir).is_dir():
        val_path = Path(val_dir)
        val_ds = BrainTumorBinaryTriageDataset(
            root_dir=val_path,
            target_size=target_size,
            do_skull_strip=do_skull_strip,
            norm_type=norm_type,
            as_grayscale=as_grayscale,
            transform=get_default_val_transform(),
        )
        train_ds = BrainTumorBinaryTriageDataset(
            root_dir=train_path,
            target_size=target_size,
            do_skull_strip=do_skull_strip,
            norm_type=norm_type,
            as_grayscale=as_grayscale,
            transform=get_default_train_transform(),
            samples=all_train_samples,
        )
    else:
        # Split train samples deterministically
        rng = random.Random(random_seed)
        shuffled = all_train_samples.copy()
        rng.shuffle(shuffled)
        val_len = int(len(shuffled) * val_split_from_train)
        val_samples = shuffled[:val_len]
        train_samples = shuffled[val_len:]

        train_ds = BrainTumorBinaryTriageDataset(
            root_dir=train_path,
            target_size=target_size,
            do_skull_strip=do_skull_strip,
            norm_type=norm_type,
            as_grayscale=as_grayscale,
            transform=get_default_train_transform(),
            samples=train_samples,
        )
        val_ds = BrainTumorBinaryTriageDataset(
            root_dir=train_path,
            target_size=target_size,
            do_skull_strip=do_skull_strip,
            norm_type=norm_type,
            as_grayscale=as_grayscale,
            transform=get_default_val_transform(),
            samples=val_samples,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader



def get_default_train_transform() -> ComposeDual:
    """Standard train augmentations: horizontal flip, vertical flip, rotate90, to tensor."""
    return ComposeDual([
        RandomHorizontalFlipDual(p=0.5),
        RandomVerticalFlipDual(p=0.2),
        RandomRotate90Dual(p=0.3),
        ToTensorDual(),
    ])


def get_default_val_transform() -> ComposeDual:
    """Validation/test deterministic transform: conversion to tensor."""
    return ComposeDual([
        ToTensorDual(),
    ])


def create_segmentation_dataloaders(
    root_dir: Union[str, Path],
    batch_size: int = 16,
    val_split: float = 0.15,
    test_split: float = 0.10,
    target_size: Tuple[int, int] = (256, 256),
    do_skull_strip: bool = True,
    norm_type: str = "z_score",
    as_grayscale: bool = True,
    num_workers: int = 2,
    random_seed: int = 42,
    shuffle: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Splits segmentation dataset into Train, Validation, and Test sets and
    returns configured PyTorch DataLoader instances.
    """
    root_path = Path(root_dir)
    # Collect all file pairs
    temp_dataset = BrainTumorSegmentationDataset(
        root_dir=root_path,
        target_size=target_size,
        do_skull_strip=False,
    )
    all_samples = temp_dataset.samples

    # Deterministic split
    rng = random.Random(random_seed)
    shuffled_samples = all_samples.copy()
    rng.shuffle(shuffled_samples)

    total = len(shuffled_samples)
    val_count = int(total * val_split)
    test_count = int(total * test_split)
    train_count = total - val_count - test_count

    train_pairs = shuffled_samples[:train_count]
    val_pairs = shuffled_samples[train_count:train_count + val_count]
    test_pairs = shuffled_samples[train_count + val_count:]

    train_ds = BrainTumorSegmentationDataset(
        root_dir=root_path,
        target_size=target_size,
        do_skull_strip=do_skull_strip,
        norm_type=norm_type,
        as_grayscale=as_grayscale,
        transform=get_default_train_transform(),
        file_pairs=train_pairs,
    )

    val_ds = BrainTumorSegmentationDataset(
        root_dir=root_path,
        target_size=target_size,
        do_skull_strip=do_skull_strip,
        norm_type=norm_type,
        as_grayscale=as_grayscale,
        transform=get_default_val_transform(),
        file_pairs=val_pairs,
    )

    test_ds = BrainTumorSegmentationDataset(
        root_dir=root_path,
        target_size=target_size,
        do_skull_strip=do_skull_strip,
        norm_type=norm_type,
        as_grayscale=as_grayscale,
        transform=get_default_val_transform(),
        file_pairs=test_pairs,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader
