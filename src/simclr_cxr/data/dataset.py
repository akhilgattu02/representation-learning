"""PneumoniaMNIST chest X-ray datasets and the LightningDataModule."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, Literal, TypeAlias, TypeVar

import lightning as L
import numpy as np
import torch
from medmnist import PneumoniaMNIST
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..config import INPUT_SIZE, Variant
from ..domain import CLASS_NAMES, LungSegmenter
from .transforms import ImageTransform, JointAugment, get_transforms

__all__ = ["CLASS_NAMES", "DataMode", "LungMaskDataset", "XRayDataModule", "XRayDataset"]

Split: TypeAlias = Literal["train", "val", "test"]
DataMode: TypeAlias = Literal["contrastive", "eval", "lung"]
T_co = TypeVar("T_co", covariant=True)


class XRayDataset(Dataset[tuple[T_co, int]], Generic[T_co]):
    """Wraps a MedMNIST split, yielding (transform(PIL image), int label)."""

    def __init__(self, split: Split, root: str, size: int,
                 transform: Callable[[Image.Image], T_co]) -> None:
        self.ds = PneumoniaMNIST(split=split, root=root, size=size, download=True)
        self.transform = transform

    @property
    def labels(self) -> list[int]:
        return [int(label[0]) for label in self.ds.labels]

    def raw_image(self, idx: int) -> Image.Image:
        image: Image.Image = self.ds[idx][0]
        return image

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> tuple[T_co, int]:
        img, label = self.ds[idx]  # PIL image, np.array([label])
        return self.transform(img), int(label[0])


def raw_dataset(split: Split, root: str, size: int = INPUT_SIZE) -> XRayDataset[Image.Image]:
    """The split's untransformed PIL images."""
    return XRayDataset(split, root, size, lambda image: image)


class LungMaskDataset(Dataset[tuple[torch.Tensor, int, torch.Tensor]]):
    """(eval-transformed image, label, lung-field mask 1xHxW float) for lung-guided training.

    Masks are computed once up front from the raw images. With `augment`, the image and its
    mask get the same random flip/affine.
    """

    def __init__(self, base: XRayDataset[Image.Image], transform: ImageTransform,
                 segmenter: LungSegmenter, augment: JointAugment | None = None) -> None:
        self.base, self.transform, self.augment = base, transform, augment
        self.masks = [torch.from_numpy(segmenter.segment(np.asarray(base.raw_image(i))))
                      .float()[None] for i in range(len(base))]

    @property
    def labels(self) -> list[int]:
        return self.base.labels

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        image, label = self.base[idx]
        x, mask = self.transform(image), self.masks[idx]
        if self.augment is not None:
            x, mask = self.augment(x, mask)
        return x, label, mask


class XRayDataModule(L.LightningDataModule):
    """Batches for one training stage, chosen by `mode`:

    contrastive -- two augmented views per image, every split (SimCLR pretraining)
    eval        -- single eval-transformed images (linear probe)
    lung        -- (image, label, lung mask), augmented on train (lung-guided fine-tuning);
                   needs a `segmenter`
    """

    def __init__(self, root: str = "data", size: int = INPUT_SIZE, batch_size: int = 256,
                 num_workers: int = 0, mode: DataMode = "contrastive",
                 variant: Variant = "scratch", segmenter: LungSegmenter | None = None) -> None:
        super().__init__()
        if mode == "lung" and segmenter is None:
            raise ValueError("mode='lung' needs a lung segmenter")
        self.root, self.size = root, size
        self.batch_size, self.num_workers = batch_size, num_workers
        self.mode, self.variant, self.segmenter = mode, variant, segmenter

    def _dataset(self, split: Split) -> Dataset[Any]:
        two_view_tf, eval_tf = get_transforms(self.variant, self.size)
        if self.mode == "contrastive":
            return XRayDataset(split, self.root, self.size, two_view_tf)
        if self.mode == "eval":
            return XRayDataset(split, self.root, self.size, eval_tf)
        assert self.segmenter is not None  # checked in __init__
        return LungMaskDataset(raw_dataset(split, self.root, self.size), eval_tf, self.segmenter,
                               JointAugment() if split == "train" else None)

    def setup(self, stage: str | None = None) -> None:
        self.train_ds = self._dataset("train")
        self.val_ds = self._dataset("val")
        self.test_ds = self._dataset("test")

    def _loader(self, ds: Dataset[Any], shuffle: bool, drop_last: bool = False) -> DataLoader[Any]:
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, drop_last=drop_last,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0)

    def train_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.train_ds, shuffle=True, drop_last=self.mode == "contrastive")

    def val_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.val_ds, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.test_ds, shuffle=False)
