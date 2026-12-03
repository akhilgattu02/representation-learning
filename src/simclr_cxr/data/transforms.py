"""SimCLR two-view augmentations, evaluation transforms and joint image+mask augmentation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision import tv_tensors
from torchvision.transforms import v2

from ..config import INPUT_SIZE, VARIANTS, Variant

MEAN, STD = (0.5,), (0.5,)

ImageTransform: TypeAlias = Callable[[Image.Image], torch.Tensor]
TwoViewTransform: TypeAlias = Callable[[Image.Image], tuple[torch.Tensor, torch.Tensor]]


class SimCLRTransform:
    """Returns two independently augmented views of the same image (X-ray-tuned)."""

    def __init__(self, size: int = INPUT_SIZE) -> None:
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.35, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])

    def __call__(self, img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(img), self.transform(img)


def eval_transform() -> ImageTransform:
    transform: ImageTransform = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    return transform


def get_transforms(variant: Variant,
                   size: int = INPUT_SIZE) -> tuple[TwoViewTransform, ImageTransform]:
    """(two-view contrastive transform, eval transform) for a model variant.

    "scratch": the X-ray-tuned augmentations above.
    "library": the `simclr` package's TransformsSimCLR defaults (no normalization).
    """
    if variant == "scratch":
        return SimCLRTransform(size), eval_transform()
    if variant == "library":
        from simclr.modules.transformations import TransformsSimCLR
        tf = TransformsSimCLR(size=size)
        return tf, tf.test_transform
    raise ValueError(f"unknown variant: {variant!r}, expected one of {VARIANTS}")


class JointAugment:
    """The same random flip + small affine applied to an image tensor and its lung mask, so the
    mask still marks the lungs after augmentation. Mild on purpose: anatomy must stay put."""

    def __init__(self) -> None:
        self.transform = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        ])

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_image, out_mask = self.transform(tv_tensors.Image(image), tv_tensors.Mask(mask))
        return out_image.as_subclass(torch.Tensor), out_mask.as_subclass(torch.Tensor)
