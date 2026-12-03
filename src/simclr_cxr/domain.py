"""Domain types shared by every layer: labels, array aliases, results and component interfaces.

Components depend on the protocols defined here rather than on each other's concrete classes,
so a different model, explainer, lung segmenter or region extractor can be swapped in without
touching the code that uses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

FloatMap: TypeAlias = npt.NDArray[np.floating[Any]]  # HxW map, values in [0, 1]
BoolMask: TypeAlias = npt.NDArray[np.bool_]  # HxW
GrayImage: TypeAlias = npt.NDArray[np.uint8]  # HxW, 0-255
Probabilities: TypeAlias = npt.NDArray[np.floating[Any]]  # [P(normal), P(pneumonia)]
Point: TypeAlias = tuple[float, float]  # (x, y) in pixels of the map it was traced on
Polygon: TypeAlias = tuple[Point, ...]


class Label(IntEnum):
    NORMAL = 0
    PNEUMONIA = 1

    @property
    def display(self) -> str:
        return self.name.lower()


CLASS_NAMES: tuple[str, ...] = tuple(label.display for label in Label)


@dataclass(frozen=True)
class Region:
    """One connected area of pneumonia evidence inside the lung field.

    All coordinates are in pixels of the model-input grid (e.g. 64x64): `bbox` is
    (x0, y0, x1, y1), end-exclusive; `contours` are closed outlines of the area.
    """

    zone: str  # e.g. "right lower zone" (patient's side)
    bbox: tuple[int, int, int, int]
    area_fraction: float  # share of the image covered by the region
    peak_activation: float  # max evidence inside the region, in [0, 1]
    contours: tuple[Polygon, ...] = ()

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.bbox
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"empty bounding box: {self.bbox}")
        if not 0.0 <= self.area_fraction <= 1.0:
            raise ValueError(f"area_fraction must be in [0, 1], got {self.area_fraction}")
        if not 0.0 <= self.peak_activation <= 1.0:
            raise ValueError(f"peak_activation must be in [0, 1], got {self.peak_activation}")

    def to_dict(self) -> dict[str, object]:
        return {
            "zone": self.zone,
            "bbox": list(self.bbox),
            "area_fraction": self.area_fraction,
            "peak_activation": self.peak_activation,
            "contours": [[list(p) for p in polygon] for polygon in self.contours],
        }


# ---------------------------------------------------------------------------- interfaces


class PneumoniaModel(Protocol):
    """A classifier that returns logits over `Label` and names the layer Grad-CAM explains."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...

    @property
    def cam_layer(self) -> torch.nn.Module: ...


class Explainer(Protocol):
    def explain(self, x: torch.Tensor,
                target: Label = Label.PNEUMONIA) -> tuple[FloatMap, Probabilities]:
        """Evidence map (HxW in [0, 1]) for `target` on one image, and class probabilities."""
        ...


class LungSegmenter(Protocol):
    def segment(self, image: GrayImage) -> BoolMask:
        """Lung-field mask, the same shape as `image`."""
        ...


class RegionExtractor(Protocol):
    def extract(self, cam: FloatMap, lung_field: BoolMask) -> list[Region]:
        """Regions of evidence inside the lung field, strongest first."""
        ...


class QualityCheck(Protocol):
    def check(self, image: Image.Image) -> list[str]:
        """Human-readable warnings about why a prediction on `image` may be unreliable."""
        ...
