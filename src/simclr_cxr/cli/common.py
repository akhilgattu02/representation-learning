"""Helpers shared by the evaluation CLIs."""

import torch

from ..data import XRayDataset, get_transforms
from ..models import LinearProbe


def load_probe(variant: str, device: torch.device) -> LinearProbe:
    path = f"checkpoints/{variant}/linear_probe.ckpt"
    return LinearProbe.load_from_checkpoint(path, map_location=device).eval().to(device)


def eval_dataset(split: str, variant: str, data_root: str) -> XRayDataset:
    return XRayDataset(split, data_root, 64, get_transforms(variant)[1])
