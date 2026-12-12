"""
Unit tests for Stage 2 2D U-Net Segmentation, Losses, and Metrics.
"""

import unittest
import torch

from src.models.unet import UNet, build_segmentation_model
from src.models.losses import DiceLoss, DiceBCELoss, compute_dice_score, compute_iou_score


class TestUNetModel(unittest.TestCase):

    def test_custom_unet_forward(self):
        model = UNet(in_channels=1, out_channels=1, base_features=16)
        x = torch.randn(2, 1, 128, 128)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 1, 128, 128))

        mask = model.predict_mask(x, threshold=0.5)
        self.assertEqual(mask.shape, (2, 1, 128, 128))
        self.assertTrue(set(torch.unique(mask).tolist()).issubset({0.0, 1.0}))

    def test_monai_unet_forward(self):
        model = build_segmentation_model(model_name="monai_unet", in_channels=1, out_channels=1)
        x = torch.randn(2, 1, 128, 128)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 1, 128, 128))

    def test_dice_and_iou_metrics(self):
        # Perfect overlap
        logits = torch.ones(1, 1, 32, 32) * 10.0  # sigmoid ~ 1.0
        target = torch.ones(1, 1, 32, 32)
        dice = compute_dice_score(logits, target)
        iou = compute_iou_score(logits, target)
        self.assertAlmostEqual(dice, 1.0, places=3)
        self.assertAlmostEqual(iou, 1.0, places=3)

        # Zero overlap
        logits_neg = torch.ones(1, 1, 32, 32) * -10.0  # sigmoid ~ 0.0
        dice_zero = compute_dice_score(logits_neg, target)
        self.assertAlmostEqual(dice_zero, 0.0, places=3)

    def test_dice_bce_loss(self):
        criterion = DiceBCELoss(alpha=0.5, beta=0.5)
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()

        loss = criterion(logits, target)
        self.assertTrue(loss.item() > 0)

        loss.backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
