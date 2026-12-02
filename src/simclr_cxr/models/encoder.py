"""ResNet-18 backbone adapted to small single-channel X-rays."""

import torch.nn as nn
from torchvision.models import resnet18

FEATURE_DIM = 512


def build_encoder() -> nn.Module:
    """ResNet-18 with a 1-channel 3x3 stem for 64x64 inputs; outputs 512-d features."""
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.fc = nn.Identity()
    return net
