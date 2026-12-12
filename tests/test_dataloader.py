"""
Unit tests for PyTorch Dataset and DataLoader implementations.
"""

import unittest
import torch

import config
from src.data.dataset import (
    BrainTumorSegmentationDataset,
    create_segmentation_dataloaders,
    BrainTumorClassificationDataset,
)
from src.data.transforms import RandomHorizontalFlipDual, ToTensorDual
import numpy as np


class TestDataLoader(unittest.TestCase):

    def test_dual_transforms(self):
        img = np.arange(16).reshape((4, 4)).astype(np.float32)
        mask = np.ones((4, 4), dtype=np.float32)

        flipper = RandomHorizontalFlipDual(p=1.0)
        flipped_img, flipped_mask = flipper(img, mask)

        # Check that both image and mask were flipped
        np.testing.assert_array_equal(flipped_img, np.fliplr(img))
        np.testing.assert_array_equal(flipped_mask, np.fliplr(mask))

        to_tensor = ToTensorDual()
        t_img, t_mask = to_tensor(flipped_img, flipped_mask)
        self.assertEqual(t_img.shape, (1, 4, 4))
        self.assertEqual(t_mask.shape, (1, 4, 4))
        self.assertEqual(t_img.dtype, torch.float32)
        self.assertEqual(t_mask.dtype, torch.float32)

    @unittest.skipUnless(config.SEGMENTATION_DIR.is_dir(), "Requires local DATASET/Segmentation directory")
    def test_segmentation_dataset_item(self):
        ds = BrainTumorSegmentationDataset(
            root_dir=config.SEGMENTATION_DIR,
            target_size=(128, 128),
            do_skull_strip=False,
            norm_type="z_score",
            as_grayscale=True,
        )
        self.assertGreater(len(ds), 0)

        sample = ds[0]
        self.assertIn("image", sample)
        self.assertIn("mask", sample)
        self.assertIn("class_name", sample)

        self.assertEqual(sample["image"].shape, (1, 128, 128))
        self.assertEqual(sample["mask"].shape, (1, 128, 128))
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertEqual(sample["mask"].dtype, torch.float32)

    @unittest.skipUnless(config.SEGMENTATION_DIR.is_dir(), "Requires local DATASET/Segmentation directory")
    def test_segmentation_dataloaders_split(self):
        train_l, val_l, test_l = create_segmentation_dataloaders(
            root_dir=config.SEGMENTATION_DIR,
            batch_size=4,
            val_split=0.1,
            test_split=0.1,
            target_size=(128, 128),
            do_skull_strip=False,
            num_workers=0,
        )

        total_samples = len(train_l.dataset) + len(val_l.dataset) + len(test_l.dataset)
        self.assertEqual(total_samples, 2192)

        batch = next(iter(train_l))
        self.assertEqual(batch["image"].shape, (4, 1, 128, 128))
        self.assertEqual(batch["mask"].shape, (4, 1, 128, 128))


if __name__ == "__main__":
    unittest.main()
