import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class TinyDetector(nn.Module):
    """Small randomly initialized, anchor-free, single-scale grid detector."""

    def __init__(self, num_classes):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.num_classes = int(num_classes)
        self.network = nn.Sequential(
            ConvBlock(3, 24, 2),
            ConvBlock(24, 48, 2),
            ConvBlock(48, 96, 2),
            ConvBlock(96, 128),
            nn.Conv2d(128, 5 + self.num_classes, 1),
        )

    def forward(self, images):
        return self.network(images).permute(0, 2, 3, 1).contiguous()
