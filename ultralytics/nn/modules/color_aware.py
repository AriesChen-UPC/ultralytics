# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Color-aware modules for enhanced feature extraction with similar colors."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, autopad
from .block import C3k2, C2PSA, Attention, Bottleneck, PSABlock

__all__ = (
    "ColorAttention",
    "ColorSpaceConv",
    "ColorEnhancedConv",
    "ColorAwareC3k2",
    "ColorAwareC2PSA",
    "ColorChannelAttention",
    "ColorSpatialAttention",
)


class ColorSpaceTransform(nn.Module):
    """Transform RGB to multiple color spaces for better color discrimination.

    This module creates color-enhanced features by transforming RGB to HSV-like and LAB-like
    representations, which are more suitable for distinguishing similar colors.

    Attributes:
        use_hsv (bool): Whether to include HSV-like transformation.
        use_lab (bool): Whether to include LAB-like transformation.
    """

    def __init__(self, use_hsv: bool = True, use_lab: bool = True):
        """Initialize color space transformation module.

        Args:
            use_hsv (bool): Enable HSV-like transformation.
            use_lab (bool): Enable LAB-like transformation.
        """
        super().__init__()
        self.use_hsv = use_hsv
        self.use_lab = use_lab

    def rgb_to_hsv_approx(self, rgb: torch.Tensor) -> torch.Tensor:
        """Approximate RGB to HSV transformation (differentiable).

        Args:
            rgb (torch.Tensor): Input RGB tensor [B, 3, H, W] normalized to [0, 1].

        Returns:
            (torch.Tensor): HSV-like tensor [B, 3, H, W].
        """
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

        max_rgb, _ = rgb.max(dim=1, keepdim=True)
        min_rgb, _ = rgb.min(dim=1, keepdim=True)
        diff = max_rgb - min_rgb

        # Value channel
        v = max_rgb

        # Saturation channel
        s = diff / (max_rgb + 1e-7)

        # Hue channel (approximated for differentiability)
        h = torch.zeros_like(v)
        mask_r = (max_rgb == r) & (diff > 1e-7)
        mask_g = (max_rgb == g) & (diff > 1e-7)
        mask_b = (max_rgb == b) & (diff > 1e-7)

        h[mask_r] = ((g[mask_r] - b[mask_r]) / diff[mask_r]) % 6
        h[mask_g] = ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 2
        h[mask_b] = ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 4
        h = h / 6.0  # Normalize to [0, 1]

        return torch.cat([h, s, v], dim=1)

    def rgb_to_lab_approx(self, rgb: torch.Tensor) -> torch.Tensor:
        """Approximate RGB to LAB transformation (differentiable).

        Args:
            rgb (torch.Tensor): Input RGB tensor [B, 3, H, W] normalized to [0, 1].

        Returns:
            (torch.Tensor): LAB-like tensor [B, 3, H, W].
        """
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

        # Simple linear approximation of LAB
        l = 0.299 * r + 0.587 * g + 0.114 * b  # Luminance
        a = 0.5 * (r - g) + 0.5  # Red-Green opponent
        b_channel = 0.5 * (0.5 * (r + g) - b) + 0.5  # Blue-Yellow opponent

        return torch.cat([l, a, b_channel], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform input to color-enhanced feature space.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W]. If C > 3, only first 3 channels are used.

        Returns:
            (torch.Tensor): Color-enhanced features [B, C_out, H, W].
        """
        # Normalize RGB channels to [0, 1] for color space transforms
        rgb = x[:, :3] if x.shape[1] >= 3 else x
        rgb_normalized = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-7)

        features = [x]  # Keep original features

        if self.use_hsv:
            hsv = self.rgb_to_hsv_approx(rgb_normalized)
            features.append(hsv)

        if self.use_lab:
            lab = self.rgb_to_lab_approx(rgb_normalized)
            features.append(lab)

        return torch.cat(features, dim=1)


class ColorChannelAttention(nn.Module):
    """Channel attention module specialized for color features.

    This module applies squeeze-and-excitation style attention with a focus on
    color channel relationships.

    Attributes:
        avg_pool (nn.AdaptiveAvgPool2d): Global average pooling.
        max_pool (nn.AdaptiveMaxPool2d): Global max pooling.
        fc (nn.Sequential): Shared MLP for attention generation.
    """

    def __init__(self, channels: int, reduction: int = 16):
        """Initialize color channel attention.

        Args:
            channels (int): Number of input channels.
            reduction (int): Reduction ratio for bottleneck.
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color channel attention.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W].

        Returns:
            (torch.Tensor): Attention weights [B, C, 1, 1].
        """
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = torch.sigmoid(avg_out + max_out)
        return attention


class ColorSpatialAttention(nn.Module):
    """Spatial attention module specialized for color-based regions.

    This module generates spatial attention maps based on color similarity.

    Attributes:
        conv (nn.Conv2d): Convolution for spatial attention generation.
    """

    def __init__(self, kernel_size: int = 7):
        """Initialize color spatial attention.

        Args:
            kernel_size (int): Convolution kernel size.
        """
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color spatial attention.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W].

        Returns:
            (torch.Tensor): Spatial attention map [B, 1, H, W].
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        attention = torch.sigmoid(self.conv(spatial))
        return attention


class ColorAttention(nn.Module):
    """Combined color-aware attention mechanism.

    This module combines channel and spatial attention specialized for color features,
    helping the network focus on color-discriminative regions.

    Attributes:
        channel_attn (ColorChannelAttention): Channel attention module.
        spatial_attn (ColorSpatialAttention): Spatial attention module.
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        """Initialize color attention module.

        Args:
            channels (int): Number of input channels.
            reduction (int): Channel reduction ratio.
            kernel_size (int): Spatial attention kernel size.
        """
        super().__init__()
        self.channel_attn = ColorChannelAttention(channels, reduction)
        self.spatial_attn = ColorSpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color-aware attention.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W].

        Returns:
            (torch.Tensor): Attention-weighted features [B, C, H, W].
        """
        # Channel attention
        x = x * self.channel_attn(x)
        # Spatial attention
        x = x * self.spatial_attn(x)
        return x


class ColorSpaceConv(nn.Module):
    """Convolution with color space transformation for enhanced color discrimination.

    This module transforms input to multiple color spaces and applies convolution,
    enabling better feature extraction for similar colors.

    Attributes:
        color_transform (ColorSpaceTransform): Color space transformation module.
        conv (Conv): Convolution on transformed features.
        fusion (Conv): 1x1 convolution to fuse multi-space features.
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, d: int = 1, act=True):
        """Initialize color space convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.color_transform = ColorSpaceTransform(use_hsv=True, use_lab=True)

        # Calculate expanded channels (original + hsv + lab)
        c_expanded = c1 + 6 if c1 >= 3 else c1

        self.conv = Conv(c_expanded, c2, k, s, p, g, d, act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color space convolution.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W].

        Returns:
            (torch.Tensor): Convolved features [B, C2, H, W].
        """
        x_transformed = self.color_transform(x)
        return self.conv(x_transformed)


class ColorEnhancedConv(nn.Module):
    """Enhanced convolution with color attention mechanism.

    This module combines standard convolution with color-aware attention
    to improve feature extraction for color-similar objects.

    Attributes:
        conv (Conv): Standard convolution layer.
        color_attn (ColorAttention): Color attention module.
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, d: int = 1, act=True):
        """Initialize color enhanced convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = Conv(c1, c2, k, s, p, g, d, act)
        self.color_attn = ColorAttention(c2, reduction=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color enhanced convolution.

        Args:
            x (torch.Tensor): Input tensor [B, C, H, W].

        Returns:
            (torch.Tensor): Enhanced features [B, C2, H, W].
        """
        x = self.conv(x)
        x = self.color_attn(x)
        return x


class ColorAwareBottleneck(nn.Module):
    """Bottleneck block with color awareness.

    This is an enhanced bottleneck that uses color-enhanced convolutions
    for better discrimination of similar colors.

    Attributes:
        cv1 (ColorEnhancedConv): First 1x1 convolution with color attention.
        cv2 (Conv): Second 3x3 convolution.
        add (bool): Whether to add shortcut.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k=(3, 3), e: float = 0.5):
        """Initialize color-aware bottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for the two convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = ColorEnhancedConv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply color-aware bottleneck.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class ColorAwareC3k2(C3k2):
    """Color-aware C3k2 module for enhanced feature extraction with similar colors.

    This module extends C3k2 with color-aware bottleneck blocks to improve
    performance on images with similar colors.

    Attributes:
        Inherits from C3k2 with color-aware bottleneck blocks.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, g: int = 1, shortcut: bool = True
    ):
        """Initialize ColorAwareC3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        # Replace standard bottlenecks with color-aware ones
        self.m = nn.ModuleList(ColorAwareBottleneck(self.c, self.c, shortcut, g) for _ in range(n))


class ColorAwareC2PSA(C2PSA):
    """Color-aware C2PSA module with enhanced attention for color features.

    This module extends C2PSA with color space transformations at the input
    to improve attention on color-discriminative features.

    Attributes:
        color_transform (ColorSpaceConv): Color space transformation layer.
        Inherits other attributes from C2PSA.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize ColorAwareC2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, e)
        # Add color attention before PSA blocks
        self.color_attn = ColorAttention(c1, reduction=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass with color awareness.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after color-aware attention and PSA processing.
        """
        # Apply color attention first
        x = self.color_attn(x)
        # Then apply standard C2PSA forward
        return super().forward(x)
