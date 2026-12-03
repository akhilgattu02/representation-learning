"""ResNet-18 backbone adapted to small single-channel X-rays."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torchvision.models import ResNet, resnet18

FEATURE_DIM = 512


def build_encoder() -> ResNet:
    """ResNet-18 with a 1-channel 3x3 stem for 64x64 inputs; outputs 512-d features."""
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.fc = nn.Identity()
    return net


def high_resolution(encoder: ResNet) -> ResNet:
    """A copy of `encoder` without the stem max-pool: same weights, but every feature map is
    twice as wide (layer4 is 8x8 instead of 4x4 at 64px), so evidence maps can tell the heart
    from the lung next to it."""
    encoder = copy.deepcopy(encoder)
    encoder.maxpool = nn.Identity()
    return encoder


def feature_maps(encoder: ResNet, x: torch.Tensor) -> torch.Tensor:
    """layer4 activations (B x 512 x h x w): the encoder's forward pass before pooling."""
    x = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
    return encoder.layer4(encoder.layer3(encoder.layer2(encoder.layer1(x))))  # type: ignore[no-any-return]
