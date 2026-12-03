"""Checks that flag inputs the model was not trained on, so a confident-looking probability on a
screenshot, a photo or a collage is not taken at face value. They warn; they never block."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from ..config import INPUT_SIZE
from ..domain import LungSegmenter, QualityCheck


class ColourCheck:
    """X-rays are grayscale; noticeable colour suggests a photo, screenshot or annotated figure."""

    def __init__(self, max_mean_saturation: float = 0.12) -> None:
        self.max_mean_saturation = max_mean_saturation

    def check(self, image: Image.Image) -> list[str]:
        if image.mode in ("1", "L", "LA", "I", "I;16", "F"):
            return []
        saturation = np.asarray(image.convert("RGB").convert("HSV"))[..., 1] / 255.0
        if float(saturation.mean()) > self.max_mean_saturation:
            return ["The image is in colour; chest X-rays are grayscale. It may be a photo, a "
                    "screenshot or an annotated figure, which the model was not trained on."]
        return []


class AspectRatioCheck:
    """A single frontal chest film is roughly square; very wide or tall images are often
    collages of several X-rays or include captions."""

    def __init__(self, max_ratio: float = 1.5) -> None:
        if max_ratio < 1:
            raise ValueError(f"max_ratio must be >= 1, got {max_ratio}")
        self.max_ratio = max_ratio

    def check(self, image: Image.Image) -> list[str]:
        ratio = max(image.width, image.height) / min(image.width, image.height)
        if ratio > self.max_ratio:
            return [f"The image is {ratio:.1f}x longer on one side. It may contain several "
                    "X-rays or captions; upload a single frontal chest X-ray."]
        return []


class CollageCheck:
    """Collages (figures with several X-rays in a grid) have uniform gutters: interior rows or
    columns that are almost constant across the whole image. A radiograph never does."""

    def __init__(self, max_line_std: float = 1.5, interior: tuple[float, float] = (0.2, 0.8),
                 work_size: int = 256) -> None:
        self.max_line_std, self.interior, self.work_size = max_line_std, interior, work_size

    def _has_gutter(self, gray: np.ndarray, axis: int) -> bool:
        n = gray.shape[1 - axis]  # number of rows (axis=1) or columns (axis=0)
        lo, hi = int(self.interior[0] * n), int(self.interior[1] * n)
        stds = gray.std(axis=axis)[lo:hi]
        return bool((stds < self.max_line_std).any())

    def check(self, image: Image.Image) -> list[str]:
        gray = np.asarray(image.convert("L").resize((self.work_size, self.work_size)),
                          dtype=np.float64)
        if self._has_gutter(gray, axis=0) or self._has_gutter(gray, axis=1):
            return ["The image seems to contain several pictures separated by blank bands (a "
                    "collage or figure). Upload one X-ray on its own."]
        return []


class ResolutionCheck:
    def __init__(self, min_side: int = INPUT_SIZE) -> None:
        self.min_side = min_side

    def check(self, image: Image.Image) -> list[str]:
        if min(image.size) < self.min_side:
            return [f"The image is only {image.width}x{image.height} pixels; fine detail is "
                    "lost."]
        return []


class LungContrastCheck:
    """On a frontal chest X-ray the lung fields are darker than the mediastinum between them.
    If they are not, the image is probably not a frontal chest X-ray (or is inverted), or the
    lungs are almost completely opaque; either way the lung outline cannot be trusted."""

    def __init__(self, segmenter: LungSegmenter, max_ratio: float = 0.97,
                 size: int = INPUT_SIZE) -> None:
        self.segmenter, self.max_ratio, self.size = segmenter, max_ratio, size

    def ratio(self, image: Image.Image) -> float:
        """Mean lung-field brightness / mean brightness of the central (mediastinum) band."""
        gray = np.asarray(image.convert("L").resize((self.size, self.size)), dtype=np.float64)
        lungs = self.segmenter.segment(gray.astype(np.uint8))
        band = np.zeros_like(lungs)
        band[self.size // 4: 3 * self.size // 4, int(0.42 * self.size): int(0.58 * self.size)] = 1
        band &= ~lungs
        if not lungs.any() or not band.any():
            return float("inf")
        return float(gray[lungs].mean() / max(gray[band].mean(), 1e-8))

    def check(self, image: Image.Image) -> list[str]:
        if self.ratio(image) > self.max_ratio:
            return ["The lung fields are not darker than the centre of the chest. This may not "
                    "be a frontal chest X-ray (or it is inverted), or the lungs are almost fully "
                    "opaque; the outlined regions may be unreliable."]
        return []


class CompositeQualityCheck:
    """Runs every check and concatenates their warnings."""

    def __init__(self, checks: Sequence[QualityCheck]) -> None:
        self.checks = tuple(checks)

    def check(self, image: Image.Image) -> list[str]:
        return [warning for c in self.checks for warning in c.check(image)]


def default_quality_check(segmenter: LungSegmenter) -> CompositeQualityCheck:
    return CompositeQualityCheck([ColourCheck(), AspectRatioCheck(), CollageCheck(),
                                  ResolutionCheck(), LungContrastCheck(segmenter)])
