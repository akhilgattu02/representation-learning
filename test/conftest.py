"""Shared fixtures: a synthetic PneumoniaMNIST and a tiny fully-trained workspace."""

import contextlib

import numpy as np
import pytest
from PIL import Image

from simclr_cxr.cli import train
from simclr_cxr.data import dataset

SPLIT_SIZES = {"train": 32, "val": 16, "test": 24}


class FakePneumoniaMNIST:
    """Drop-in for medmnist.PneumoniaMNIST: deterministic, class-dependent 64x64 images."""

    def __init__(self, split, root, size, download):
        n = SPLIT_SIZES[split]
        rng = np.random.default_rng(list(SPLIT_SIZES).index(split))
        self.labels = np.array([[i % 2] for i in range(n)])
        base = rng.integers(0, 160, size=(n, size, size))
        # "Pneumonia" images get a bright blob so the classes are learnable
        base[self.labels[:, 0] == 1, size // 4: size // 2, size // 4: 3 * size // 4] += 90
        self.imgs = base.clip(0, 255).astype(np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return Image.fromarray(self.imgs[idx]), self.labels[idx]


@pytest.fixture(scope="session", autouse=True)
def fake_dataset():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset, "PneumoniaMNIST", FakePneumoniaMNIST)
        yield FakePneumoniaMNIST


@pytest.fixture(scope="session")
def workspace(tmp_path_factory, fake_dataset):
    """A directory where both variants were trained end-to-end via the `simclr-train` CLI."""
    ws = tmp_path_factory.mktemp("workspace")
    with contextlib.chdir(ws):
        for variant in ("scratch", "library"):
            train.main(["--variant", variant, "--pretrain-epochs", "2", "--probe-epochs", "2",
                        "--batch-size", "8", "--accelerator", "cpu"])
    return ws


@pytest.fixture
def in_workspace(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    return workspace
