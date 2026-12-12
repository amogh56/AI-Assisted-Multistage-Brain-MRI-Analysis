"""
Unit tests for Stage 1 Tumor Triage Classifier.
"""

import unittest
import torch

from src.models.triage_classifier import TumorTriageClassifier, build_triage_model
from src.training.triage_trainer import evaluate_triage
from torch.utils.data import DataLoader, TensorDataset


class TestTriageModel(unittest.TestCase):

    def test_resnet18_triage_forward(self):
        model = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
        x = torch.randn(2, 1, 128, 128)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 1))

        probs = model.predict_proba(x)
        self.assertEqual(probs.shape, (2, 1))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_mobilenet_v2_triage_forward(self):
        model = build_triage_model(backbone="mobilenet_v2", pretrained=False, in_channels=1)
        x = torch.randn(2, 1, 128, 128)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 1))

    def test_evaluate_triage_metrics(self):
        model = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
        # Mock dataset with fake batches
        images = torch.randn(4, 1, 64, 64)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

        class MockDS:
            def __len__(self): return 4
            def __getitem__(self, idx):
                return {"image": images[idx], "label": labels[idx]}

        loader = DataLoader(MockDS(), batch_size=2)
        metrics = evaluate_triage(
            model=model,
            dataloader=loader,
            criterion=torch.nn.BCEWithLogitsLoss(),
            device=torch.device("cpu"),
        )

        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
