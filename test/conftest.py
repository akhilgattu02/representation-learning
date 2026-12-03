"""Shared fixtures: a synthetic chest-like PneumoniaMNIST and a tiny fully-trained workspace."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from simclr_cxr.cli import train
from simclr_cxr.data import dataset

SPLIT_SIZES = {"train": 32, "val": 16, "test": 24}


def synthetic_chest(rng: np.random.Generator, pneumonia: bool = False,
                    size: int = 64) -> npt.NDArray[np.uint8]:
    """Bright body, two dark elliptical lungs either side of a bright spine; pneumonia adds a
    bright consolidation in the lower part of the image-left lung."""
    yy, xx = np.mgrid[:size, :size] / size
    img = 175 + rng.normal(0, 8, (size, size))
    for cx in (0.31, 0.69):
        img[((xx - cx) / 0.14) ** 2 + ((yy - 0.5) / 0.32) ** 2 <= 1] = 60
    img[:, int(0.47 * size): int(0.53 * size)] = 225  # spine
    if pneumonia:
        img[((xx - 0.30) / 0.09) ** 2 + ((yy - 0.66) / 0.1) ** 2 <= 1] = 165
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


class FakePneumoniaMNIST:
    """Drop-in for medmnist.PneumoniaMNIST: deterministic, class-dependent chest-like images."""

    def __init__(self, split: str, root: str, size: int, download: bool) -> None:
        n = SPLIT_SIZES[split]
        rng = np.random.default_rng(list(SPLIT_SIZES).index(split))
        self.labels = np.array([[i % 2] for i in range(n)])
        self.imgs = np.stack([synthetic_chest(rng, bool(label[0]), size) for label in self.labels])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[Image.Image, npt.NDArray[np.int64]]:
        return Image.fromarray(self.imgs[idx]), self.labels[idx]


@pytest.fixture(scope="session", autouse=True)
def fake_dataset() -> Iterator[type[FakePneumoniaMNIST]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset, "PneumoniaMNIST", FakePneumoniaMNIST)
        yield FakePneumoniaMNIST


@pytest.fixture
def chest() -> npt.NDArray[np.uint8]:
    return synthetic_chest(np.random.default_rng(0), pneumonia=True)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory, fake_dataset: object) -> Path:
    """A directory where both variants were trained end-to-end via the `simclr-train` CLI."""
    ws = tmp_path_factory.mktemp("workspace")
    with contextlib.chdir(ws):
        for variant in ("scratch", "library"):
            train.main(["--variant", variant, "--pretrain-epochs", "2", "--probe-epochs", "2",
                        "--finetune-epochs", "2", "--batch-size", "8",
                        "--finetune-batch-size", "8", "--accelerator", "cpu"])
    return ws


@pytest.fixture
def in_workspace(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(workspace)
    return workspace
