"""simclr-build-atlas: rebuild the lung-field atlas from the normal training images.

  simclr-build-atlas                          # -> src/simclr_cxr/anatomy/assets/lung_atlas_64.npy
  simclr-build-atlas --out my_atlas.npy

The package ships a prebuilt atlas; rebuild only if you change the data or the size.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

import numpy as np

from ..anatomy import build_lung_atlas, save_atlas
from ..anatomy.lung_field import ATLAS_RESOURCE
from ..data import raw_dataset
from ..domain import Label
from .common import add_data_root, parser


def default_output() -> Path:
    return Path(str(resources.files("simclr_cxr.anatomy") / "assets" / ATLAS_RESOURCE))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    add_data_root(p)
    p.add_argument("--out", type=Path, help="default: the packaged atlas")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> Path:
    train = raw_dataset("train", args.data_root)
    normal = (np.asarray(train.raw_image(i)) for i, y in enumerate(train.labels)
              if y == Label.NORMAL)
    path = save_atlas(build_lung_atlas(normal), args.out or default_output())
    print(f"wrote {path}")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
