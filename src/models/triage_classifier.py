"""
Tumor Detection & Triage Classifier (Stage 1).
Implements lightweight transfer-learning CNN backbones (ResNet18, MobileNetV2)
for rapid binary triage:
  0 = No Tumor
  1 = Tumor Present
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torchvision.models as models


class TumorTriageClassifier(nn.Module):
    """
    Lightweight Binary Classifier for MRI Tumor Triage.
    Predicts raw logit for binary cross-entropy loss (0: No Tumor, 1: Tumor Present).
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        in_channels: int = 1,
        dropout: float = 0.3,
        num_classes: int = 1,
    ):
        """
        Args:
            backbone: "resnet18" or "mobilenet_v2".
            pretrained: Whether to load ImageNet pretrained weights.
            in_channels: Number of input channels (1 for grayscale MRI, 3 for RGB).
            dropout: Dropout probability before the classification head.
            num_classes: 1 for binary triage (BCE), or >1 (e.g. 4) for multi-class subtyping.
        """
        super().__init__()
        self.backbone_name = backbone.lower()
        self.in_channels = in_channels
        self.num_classes = num_classes

        if self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base_model = models.resnet18(weights=weights)

            # Adapt first convolutional layer if in_channels != 3
            if in_channels != 3:
                orig_conv = base_model.conv1
                new_conv = nn.Conv2d(
                    in_channels,
                    orig_conv.out_channels,
                    kernel_size=orig_conv.kernel_size,
                    stride=orig_conv.stride,
                    padding=orig_conv.padding,
                    bias=orig_conv.bias is not None,
                )
                if pretrained:
                    # Initialize by averaging the 3 RGB channel weights
                    with torch.no_grad():
                        new_conv.weight.copy_(orig_conv.weight.mean(dim=1, keepdim=True))
                base_model.conv1 = new_conv

            num_features = base_model.fc.in_features
            base_model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(num_features, num_classes)
            )
            self.model = base_model

        elif self.backbone_name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            base_model = models.mobilenet_v2(weights=weights)

            if in_channels != 3:
                orig_conv = base_model.features[0][0]
                new_conv = nn.Conv2d(
                    in_channels,
                    orig_conv.out_channels,
                    kernel_size=orig_conv.kernel_size,
                    stride=orig_conv.stride,
                    padding=orig_conv.padding,
                    bias=orig_conv.bias is not None,
                )
                if pretrained:
                    with torch.no_grad():
                        new_conv.weight.copy_(orig_conv.weight.mean(dim=1, keepdim=True))
                base_model.features[0][0] = new_conv

            num_features = base_model.classifier[1].in_features
            base_model.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(num_features, num_classes)
            )
            self.model = base_model
        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose 'resnet18' or 'mobilenet_v2'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (B, C, H, W).
        Returns:
            Logits of shape (B, 1) if binary or (B, num_classes) if multiclass.
        """
        return self.model(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns predicted probability: Sigmoid if binary (B, 1), Softmax if multiclass (B, C)."""
        logits = self.forward(x)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)


def build_triage_model(
    backbone: str = "resnet18",
    pretrained: bool = True,
    in_channels: int = 1,
    dropout: float = 0.3,
    num_classes: int = 1,
) -> TumorTriageClassifier:
    """Factory function for TumorTriageClassifier."""
    return TumorTriageClassifier(
        backbone=backbone,
        pretrained=pretrained,
        in_channels=in_channels,
        dropout=dropout,
        num_classes=num_classes,
    )
