"""Compact CNN model with uniform `.base` / `.classifier` split for fast CPU tests and 28x28/32x32 images."""

import torch
from torch import nn
import torch.nn.functional as F


class SmallCNNBackbone(nn.Module):
    def __init__(self, input_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.feat_dim = 32 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.max_pool(F.relu(self.conv1(x)))
        x = self.max_pool(F.relu(self.conv2(x)))
        x = self.avg_pool(F.relu(self.conv3(x)))
        return torch.flatten(x, 1)


class SmallCNN(nn.Module):
    """Complete 3-conv + 1-FC CNN exposing `.base` and `.classifier`."""

    def __init__(self, input_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.base = SmallCNNBackbone(input_channels=input_channels)
        self.classifier = nn.Linear(self.base.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.base(x))


