"""
Explainable AI (XAI) — Grad-CAM Implementation for Brain Tumor Detection.
Attaches gradient and activation hooks onto the final convolutional block of
CNN backbones (ResNet-18, MobileNetV2) to generate visual heatmap overlays
pinpointing the network's pathological regions of focus.
"""

from typing import Tuple, Optional, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    Visualizes the anatomical regions that influenced the model's triage decision.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        """
        Args:
            model: PyTorch classification model (e.g. TumorTriageClassifier).
            target_layer: The target convolutional layer to inspect. If None,
                          automatically identifies the last Conv2d layer.
        """
        self.model = model
        self.model.eval()

        if target_layer is None:
            self.target_layer = self._find_last_conv_layer(model)
        else:
            self.target_layer = target_layer

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        # Register forward and backward hooks
        self._register_hooks()

    def _find_last_conv_layer(self, module: nn.Module) -> nn.Module:
        """Find the final nn.Conv2d layer in the model hierarchy."""
        last_conv = None
        for name, m in module.named_modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise ValueError("No nn.Conv2d layer discovered in the model.")
        return last_conv

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_score: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """
        Compute the Grad-CAM heatmap for an input tensor.

        Args:
            input_tensor: Shape (1, C, H, W) on the appropriate device.
            target_score: Optional target scalar for backward pass.
                          If None, backpropagates through the binary tumor logit.

        Returns:
            Normalized 2D heatmap array of shape (H, W) with values in [0.0, 1.0].
        """
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)

        # For binary classification (B, 1), target score is the positive tumor logit
        if target_score is None:
            score = logits[0, 0]
        else:
            score = target_score

        # Backward pass to compute gradients with respect to activations
        score.backward(retain_graph=True)

        # Gradients: (1, C, H_feat, W_feat), Activations: (1, C, H_feat, W_feat)
        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError("Failed to capture gradients or activations in hooks.")

        # Global average pooling of gradients over spatial dimensions (height, width)
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # Shape: (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # Shape: (1, 1, H_feat, W_feat)

        # Apply ReLU to capture features with a positive influence on tumor score
        cam = F.relu(cam)

        # Resize CAM to match input image resolution (H, W)
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)

        cam_np = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = np.min(cam_np), np.max(cam_np)
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)

        return cam_norm


def overlay_cam_on_image(
    image: np.ndarray,
    cam_mask: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Blend normalized Grad-CAM heatmap with original MRI image.

    Args:
        image: Original or preprocessed MRI image (H, W) or (H, W, C).
        cam_mask: 2D float array (H, W) in range [0.0, 1.0].
        alpha: Blending weight for the heatmap (0.0: only image, 1.0: only heatmap).
        colormap: OpenCV colormap (default: COLORMAP_JET).

    Returns:
        Tuple of (colored_heatmap_rgb, blended_overlay_rgb) as uint8 arrays.
    """
    # Normalize image to uint8 RGB [0..255]
    if image.dtype != np.uint8:
        img_norm = ((image - np.min(image)) / (np.max(image) - np.min(image) + 1e-8) * 255).astype(np.uint8)
    else:
        img_norm = image.copy()

    if img_norm.ndim == 2:
        img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
    elif img_norm.shape[2] == 1:
        img_rgb = cv2.cvtColor(img_norm.squeeze(), cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = img_norm.copy()

    # Convert CAM to 0-255 uint8 heatmap
    cam_uint8 = (cam_mask * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(cam_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Alpha blend: (1 - alpha) * image + alpha * heatmap
    blended = cv2.addWeighted(img_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    return heatmap_rgb, blended
