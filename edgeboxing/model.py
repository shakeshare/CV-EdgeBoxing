import torch
from torch import nn


DEFAULT_NUM_SLOTS = 4


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class TinyDetector(nn.Module):
    """Randomly initialized anchor-free grid detector with multiple cell slots."""

    def __init__(self, num_classes, num_slots=DEFAULT_NUM_SLOTS):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        self.num_classes = int(num_classes)
        self.num_slots = int(num_slots)
        self.prediction_size = 5 + self.num_classes
        self.network = nn.Sequential(
            ConvBlock(3, 24, 2),
            ConvBlock(24, 48, 2),
            ConvBlock(48, 96, 2),
            ConvBlock(96, 128),
            nn.Conv2d(128, self.num_slots * self.prediction_size, 1),
        )

    def forward(self, images):
        predictions = self.network(images).permute(0, 2, 3, 1).contiguous()
        batch, grid_h, grid_w, _ = predictions.shape
        return predictions.reshape(
            batch, grid_h, grid_w, self.num_slots, self.prediction_size
        )
