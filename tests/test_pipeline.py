"""
Unit test for MultistageBrainMRIPipeline covering Stages 1 to 5.
"""

import unittest
import numpy as np
import torch

from src.pipeline import MultistageBrainMRIPipeline


class TestMultistageBrainMRIPipeline(unittest.TestCase):

    def setUp(self):
        self.pipeline = MultistageBrainMRIPipeline()

    def test_stage_1_preprocessing(self):
        fake_img = (np.random.rand(200, 200) * 255).astype(np.uint8)
        proc_img, img_tensor, img_tensor_cls = self.pipeline.stage_1_preprocessing(
            raw_image=fake_img,
            do_skull_strip=True,
            target_size=(256, 256),
        )
        self.assertEqual(proc_img.shape, (256, 256))
        self.assertEqual(tuple(img_tensor.shape), (1, 1, 256, 256))
        self.assertEqual(tuple(img_tensor_cls.shape), (1, 1, 256, 256))

    def test_stage_4_volumetry_calculation(self):
        # 100 positive pixels with voxel spacing (1.0, 1.0, 3.0)
        # Voxel volume = 1 * 1 * 3 = 3 mm³
        # Total volume = 100 * 3 = 300 mm³ = 0.3 cm³
        fake_mask = np.zeros((256, 256), dtype=np.uint8)
        fake_mask[100:110, 100:110] = 1  # 10x10 = 100 pixels

        metrics = self.pipeline.stage_4_quantitative_volumetry(
            mask=fake_mask,
            voxel_spacing=(1.0, 1.0, 3.0),
        )
        self.assertTrue(metrics["has_tumor"])
        self.assertEqual(metrics["pixel_count"], 100)
        self.assertAlmostEqual(metrics["voxel_volume_mm3"], 3.0, places=2)
        self.assertAlmostEqual(metrics["tumor_volume_cm3"], 0.3, places=3)
        self.assertAlmostEqual(metrics["surface_area_cm2"], 1.0, places=2)

    def test_pipeline_rejects_non_mri_screenshot(self):
        # A desktop screenshot with bright background
        fake_screenshot = np.full((300, 300, 3), 240, dtype=np.uint8)
        result = self.pipeline.analyze_scan(
            raw_image=fake_screenshot,
            filename="screenshot.png",
        )
        self.assertFalse(result["is_valid_mri"])
        self.assertEqual(result["tumor_detection_result"], "Invalid Input (Not a Brain MRI)")
        self.assertEqual(result["volumetry"]["tumor_volume_cm3"], 0.0)
        self.assertFalse(result["triage"]["is_suspicious"])
        self.assertIn("rejected", result["triage"]["decision"].lower())


if __name__ == "__main__":
    unittest.main()
