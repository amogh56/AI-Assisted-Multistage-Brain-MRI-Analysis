"""
Unit tests for Volumetry Quantification and Explainable AI (Grad-CAM).
"""

import unittest
import numpy as np
import torch
import torch.nn as nn

from src.quantification.volumetry import extract_voxel_spacing, compute_tumor_volumetry
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.models.triage_classifier import build_triage_model


class TestVolumetry(unittest.TestCase):

    def test_empty_mask_volumetry(self):
        empty_mask = np.zeros((100, 100), dtype=np.uint8)
        metrics = compute_tumor_volumetry(empty_mask, voxel_spacing=(1.0, 1.0, 3.0))

        self.assertFalse(metrics["has_tumor"])
        self.assertEqual(metrics["pixel_count"], 0)
        self.assertEqual(metrics["volume_cm3"], 0.0)
        self.assertEqual(metrics["area_cm2"], 0.0)
        self.assertIsNone(metrics["centroid"])
        self.assertIsNone(metrics["bounding_box"])
        self.assertEqual(metrics["max_diameter_mm"], 0.0)

    def test_synthetic_lesion_volumetry(self):
        # 100x100 mask with a 10x10 square tumor (100 pixels) at (20..29, 40..49)
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[40:50, 20:30] = 1.0

        sx, sy, sz = 1.0, 1.0, 3.0
        metrics = compute_tumor_volumetry(mask, voxel_spacing=(sx, sy, sz))

        self.assertTrue(metrics["has_tumor"])
        self.assertEqual(metrics["pixel_count"], 100)

        # Expected in-plane area: 100 * 1.0 * 1.0 = 100 mm² = 1.0 cm²
        self.assertAlmostEqual(metrics["area_mm2"], 100.0, places=2)
        self.assertAlmostEqual(metrics["area_cm2"], 1.0, places=3)

        # Expected 3D volume: 100 * 1.0 * 1.0 * 3.0 = 300 mm³ = 0.3 cm³
        self.assertAlmostEqual(metrics["volume_mm3"], 300.0, places=2)
        self.assertAlmostEqual(metrics["volume_cm3"], 0.3, places=3)

        # Centroid check
        self.assertIsNotNone(metrics["centroid"])
        cx, cy = metrics["centroid"]
        self.assertTrue(24 <= cx <= 25)
        self.assertTrue(44 <= cy <= 45)

        # Bounding box
        bbox = metrics["bounding_box"]
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox["width_px"], 10)
        self.assertEqual(bbox["height_px"], 10)
        self.assertAlmostEqual(bbox["width_mm"], 10.0, places=2)
        self.assertAlmostEqual(bbox["height_mm"], 10.0, places=2)

    def test_extract_voxel_spacing_fallback(self):
        spacing = extract_voxel_spacing("non_existent_file.png", default_spacing=(0.9, 0.9, 2.5))
        self.assertEqual(spacing, (0.9, 0.9, 2.5))


class TestGradCAM(unittest.TestCase):

    def setUp(self):
        # Simple classifier for quick test
        self.model = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
        self.model.eval()
        self.gradcam = GradCAM(model=self.model)

    def test_gradcam_generation(self):
        dummy_input = torch.randn(1, 1, 64, 64, requires_grad=True)
        cam = self.gradcam.generate_cam(dummy_input)

        self.assertEqual(cam.shape, (64, 64))
        self.assertGreaterEqual(float(np.min(cam)), 0.0)
        self.assertLessEqual(float(np.max(cam)), 1.0)

    def test_overlay_cam_on_image(self):
        raw_img = (np.random.rand(64, 64) * 255).astype(np.uint8)
        cam_mask = np.random.rand(64, 64).astype(np.float32)

        heatmap, blended = overlay_cam_on_image(raw_img, cam_mask, alpha=0.5)

        self.assertEqual(heatmap.shape, (64, 64, 3))
        self.assertEqual(blended.shape, (64, 64, 3))
        self.assertEqual(heatmap.dtype, np.uint8)
        self.assertEqual(blended.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
