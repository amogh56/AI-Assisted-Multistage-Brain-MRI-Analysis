"""
Precision Segmentation (Stage 2) — 2D U-Net Architecture.
Implements:
  1. Native PyTorch 2D U-Net with DoubleConv encoder-decoder blocks and skip connections.
  2. Integration with MONAI UNet as an alternative engine.
  3. Model factory for segmentation architectures.
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import monai.networks.nets as monai_nets


class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm2d -> ReLU) * 2 block."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with MaxPool2d then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling via Transposed Conv (or Bilinear), concatenation with skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        super().__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        x1: Feature map from lower decoder layer (needs upsampling)
        x2: Skip connection feature map from encoder
        """
        x1 = self.up(x1)

        # Handle any possible spatial dimension differences
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])

        # Concatenate along channel dimension
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Classic 2D U-Net for Precision Brain Tumor Segmentation.
    Features 4 downsampling stages, bottleneck, and 4 upsampling stages with skip connections.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 32,
        bilinear: bool = False,
    ):
        """
        Args:
            in_channels: Input channels (1 for grayscale MRI).
            out_channels: Number of segmentation masks (1 for binary tumor mask).
            base_features: Number of filters in the first conv layer (default: 32).
            bilinear: If True, uses bilinear interpolation instead of ConvTranspose2d.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        f = base_features  # 32 -> 64 -> 128 -> 256 -> 512
        self.inc = DoubleConv(in_channels, f)
        self.down1 = Down(f, f * 2)
        self.down2 = Down(f * 2, f * 4)
        self.down3 = Down(f * 4, f * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(f * 8, f * 16 // factor)

        self.up1 = Up(f * 16, f * 8 // factor, bilinear)
        self.up2 = Up(f * 8, f * 4 // factor, bilinear)
        self.up3 = Up(f * 4, f * 2 // factor, bilinear)
        self.up4 = Up(f * 2, f, bilinear)
        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits (B, 1, H, W)."""
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

    @torch.no_grad()
    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Returns binary segmentation mask {0, 1}."""
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > threshold).float()


def build_segmentation_model(
    model_name: str = "unet",
    in_channels: int = 1,
    out_channels: int = 1,
    base_features: int = 32,
) -> nn.Module:
    """
    Factory to instantiate custom U-Net or MONAI UNet.
    """
    name = model_name.lower()
    if name == "unet":
        return UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_features=base_features,
        )
    elif name in ["monai", "monai_unet"]:
        return monai_nets.UNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        )
    else:
        raise ValueError(f"Unknown segmentation model: {model_name}. Choose 'unet' or 'monai_unet'.")
