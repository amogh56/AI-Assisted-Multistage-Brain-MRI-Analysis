"""
Unit tests for skull-stripping, resampling, and normalization.
"""

import unittest
import numpy as np
import cv2

from src.preprocessing.skull_stripping import extract_brain_mask_2d, skull_strip_2d
from src.preprocessing.normalizer import (
    resize_image,
    resize_mask,
    z_score_normalize,
    foreground_z_score_normalize,
    min_max_normalize,
    preprocess_scan,
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        # Create a synthetic brain slice: black background with a bright oval (head)
        # and a middle tissue region
        self.image = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(self.image, (50, 50), 40, 200, -1)  # Head / skull
        cv2.circle(self.image, (50, 50), 30, 150, -1)  # Brain parenchyma
        self.mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(self.mask, (50, 50), 10, 255, -1)   # Tumor

    def test_extract_brain_mask(self):
        mask = extract_brain_mask_2d(self.image)
        self.assertEqual(mask.shape, self.image.shape)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreater(np.sum(mask > 0), 0)

    def test_skull_strip_2d(self):
        stripped, brain_mask = skull_strip_2d(self.image, return_mask=True)
        self.assertEqual(stripped.shape, self.image.shape)
        # The background outside the brain mask should be 0
        self.assertEqual(stripped[0, 0], 0)

    def test_resampling_image_and_mask(self):
        target_size = (64, 64)
        res_img = resize_image(self.image, target_size=target_size)
        res_mask = resize_mask(self.mask, target_size=target_size)

        self.assertEqual(res_img.shape, target_size)
        self.assertEqual(res_mask.shape, target_size)
        # Mask must preserve discrete values (0 and 255) without fractional values
        unique_mask_vals = np.unique(res_mask)
        for v in unique_mask_vals:
            self.assertIn(v, [0, 255])

    def test_z_score_normalization(self):
        norm = z_score_normalize(self.image)
        self.assertEqual(norm.dtype, np.float32)
        self.assertAlmostEqual(float(np.mean(norm)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(norm)), 1.0, places=4)

    def test_foreground_z_score_normalization(self):
        norm = foreground_z_score_normalize(self.image)
        fg_pixels = norm[self.image > 0]
        self.assertAlmostEqual(float(np.mean(fg_pixels)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(fg_pixels)), 1.0, places=4)
        # Background should remain 0
        self.assertEqual(norm[0, 0], 0.0)

    def test_min_max_normalization(self):
        norm = min_max_normalize(self.image, 0.0, 1.0)
        self.assertAlmostEqual(float(np.min(norm)), 0.0, places=4)
        self.assertAlmostEqual(float(np.max(norm)), 1.0, places=4)

    def test_preprocess_scan_pipeline(self):
        target_size = (128, 128)
        proc_img, proc_mask = preprocess_scan(
            image=self.image,
            mask=self.mask,
            target_size=target_size,
            do_skull_strip=True,
            norm_type="z_score",
        )
        self.assertEqual(proc_img.shape, target_size)
        self.assertEqual(proc_mask.shape, target_size)
        self.assertEqual(proc_mask.dtype, np.float32)
        # Mask values should be strictly binary {0.0, 1.0}
        self.assertTrue(set(np.unique(proc_mask)).issubset({0.0, 1.0}))


    def test_validate_brain_mri_accepts_valid_slice(self):
        import config
        from src.preprocessing.mri_validator import validate_brain_mri

        sample_paths = list((config.CLASSIFICATION_TEST_DIR / "notumor").glob("*"))[:1]
        if not sample_paths and (config.BASE_DIR / "samples" / "healthy.png").is_file():
            sample_paths = [config.BASE_DIR / "samples" / "healthy.png"]
        if sample_paths:
            valid_scan = cv2.imread(str(sample_paths[0]), cv2.IMREAD_GRAYSCALE)
            is_valid, msg, diag = validate_brain_mri(valid_scan)
            self.assertTrue(is_valid, f"Expected real Brain MRI to pass, got: {msg}")
        else:
            # Fallback if dataset directory is absent
            valid_scan = np.zeros((256, 256), dtype=np.uint8)
            cv2.circle(valid_scan, (128, 128), 90, 180, -1)
            cv2.circle(valid_scan, (128, 128), 70, 120, -1)
            is_valid, msg, diag = validate_brain_mri(valid_scan, strict=False)
            self.assertTrue(is_valid, f"Expected heuristic slice to pass, got: {msg}")

    def test_validate_brain_mri_rejects_non_brain_kidney_scan(self):
        from src.preprocessing.mri_validator import validate_brain_mri
        # Simulated bilateral kidney abdominal scan on dark scanner background
        kidney = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(kidney, (128, 130), (108, 82), 0, 0, 360, 55, -1)
        cv2.ellipse(kidney, (72, 128), (22, 38), 15, 0, 360, 165, -1)
        cv2.ellipse(kidney, (184, 128), (22, 38), -15, 0, 360, 165, -1)
        cv2.circle(kidney, (128, 155), 14, 230, -1)
        is_valid, msg, diag = validate_brain_mri(kidney, strict=True)
        self.assertFalse(is_valid)
        self.assertIn("brain mri anatomy", msg.lower())

    def test_validate_brain_mri_rejects_color_photo(self):
        from src.preprocessing.mri_validator import validate_brain_mri
        # Color photo / screenshot with significant chromatic variance
        color_photo = np.full((256, 256, 3), [220, 100, 40], dtype=np.uint8)
        is_valid, msg, diag = validate_brain_mri(color_photo)
        self.assertFalse(is_valid)
        self.assertIn("chromatic variance", msg.lower())

    def test_validate_brain_mri_rejects_desktop_screenshot(self):
        from src.preprocessing.mri_validator import validate_brain_mri
        # Desktop screenshot: bright white/gray background at corners
        screenshot = np.full((300, 400, 3), 245, dtype=np.uint8)
        cv2.rectangle(screenshot, (20, 20), (200, 150), (30, 30, 30), -1)
        is_valid, msg, diag = validate_brain_mri(screenshot)
        self.assertFalse(is_valid)
        self.assertIn("corners contain bright background", msg.lower())

    def test_validate_brain_mri_rejects_empty_image(self):
        from src.preprocessing.mri_validator import validate_brain_mri
        blank = np.zeros((256, 256), dtype=np.uint8)
        is_valid, msg, diag = validate_brain_mri(blank)
        self.assertFalse(is_valid)


if __name__ == "__main__":
    unittest.main()

