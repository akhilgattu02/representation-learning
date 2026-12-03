"""Where the lungs are on a frontal chest X-ray, without any lung-segmentation labels.

Pneumonia makes lung tissue *brighter* (consolidation), so a "dark pixels are lung" rule cuts
out exactly the areas that matter. Instead the lung field comes from position: an atlas of
P(lung) per pixel, averaged over normal training images where the simple dark-pixel rule is
reliable, then shifted sideways so its midline sits on each image's spine. The atlas contains
the heart and mediastinum as *non-lung*, which is what lets training and the outlines ignore
them.
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu

from ..domain import BoolMask, FloatMap, GrayImage

ATLAS_RESOURCE = "lung_atlas_64.npy"
DEFAULT_THRESHOLD = 0.2  # P(lung) above which a pixel is in the field; generous on purpose


def _require_2d(image: np.ndarray) -> None:
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {image.shape}")


def spine_column(image: GrayImage) -> int:
    """Column of the spine: the brightest column of the central 40%, over the middle rows."""
    _require_2d(image)
    height, width = image.shape
    smooth = ndimage.gaussian_filter(image.astype(np.float64), 1.5 * width / 64)
    profile = smooth[height // 5: 4 * height // 5].mean(axis=0)
    lo, hi = int(0.3 * width), int(0.7 * width)
    return lo + int(np.argmax(profile[lo:hi]))


def dark_lung_mask(image: GrayImage, min_lung_fraction: float = 0.06) -> BoolMask | None:
    """Both lungs as dark connected areas on either side of the midline, or None if the image
    does not show two plausible lungs (e.g. opaque lungs, odd framing). Only used to build the
    atlas, from normal images."""
    _require_2d(image)
    height, width = image.shape
    smooth = ndimage.gaussian_filter(image.astype(np.float64), 1.0)
    smooth = (smooth - smooth.min()) / (np.ptp(smooth) + 1e-8)
    dark = ndimage.binary_opening(smooth < threshold_otsu(smooth))
    labels, n = ndimage.label(dark)
    candidates = []
    for i in range(1, n + 1):
        component = labels == i
        ys, xs = np.nonzero(component)
        in_top_corner = ys.min() == 0 and (xs.min() == 0 or xs.max() == width - 1)  # air
        if not in_top_corner and component.sum() > min_lung_fraction * height * width:
            candidates.append((int(component.sum()), float(xs.mean()), component))
    candidates.sort(key=lambda c: -c[0])
    right = next((c[2] for c in candidates if c[1] < 0.45 * width), None)  # image left
    left = next((c[2] for c in candidates if c[1] > 0.55 * width), None)
    if right is None or left is None:
        return None
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(right | left, iterations=2))
    fraction = float(mask.mean())
    return mask if 0.15 < fraction < 0.55 else None


def _shift_columns(array: FloatMap, dx: int) -> FloatMap:
    """Shift right by `dx` columns (left if negative), filling with zeros instead of wrapping."""
    out = np.zeros_like(array)
    if dx >= 0:
        out[:, dx:] = array[:, :array.shape[1] - dx]
    else:
        out[:, :dx] = array[:, -dx:]
    return out


def build_lung_atlas(images: Iterable[GrayImage]) -> FloatMap:
    """P(lung) per pixel from images (normal ones) with a usable dark-lung mask, each centered
    on its spine first. All images must share one shape."""
    masks = []
    for image in images:
        mask = dark_lung_mask(image)
        if mask is not None:
            masks.append(_shift_columns(mask.astype(np.float64),
                                        image.shape[1] // 2 - spine_column(image)))
    if not masks:
        raise ValueError("no image had a usable lung mask; cannot build an atlas")
    return np.mean(masks, axis=0).astype(np.float32)


def load_atlas(path: str | Path | None = None) -> FloatMap:
    """The atlas at `path`, or the one shipped with the package."""
    if path is None:
        with resources.as_file(resources.files(__package__) / "assets" / ATLAS_RESOURCE) as p:
            return np.asarray(np.load(p), dtype=np.float32)
    return np.asarray(np.load(path), dtype=np.float32)


def save_atlas(atlas: FloatMap, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, atlas.astype(np.float32))
    return path


class AtlasLungSegmenter:
    """Lung field = atlas resized to the image, centered on its spine, thresholded."""

    def __init__(self, atlas: FloatMap, threshold: float = DEFAULT_THRESHOLD) -> None:
        if atlas.ndim != 2:
            raise ValueError(f"atlas must be 2-D, got shape {atlas.shape}")
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self.atlas = atlas.astype(np.float32)
        self.threshold = threshold

    @classmethod
    def default(cls, threshold: float = DEFAULT_THRESHOLD) -> AtlasLungSegmenter:
        return cls(load_atlas(), threshold)

    def probability(self, image: GrayImage) -> FloatMap:
        """P(lung) per pixel of `image`."""
        _require_2d(image)
        height, width = image.shape
        atlas = self.atlas
        if atlas.shape != (height, width):
            atlas = np.asarray(Image.fromarray(atlas).resize((width, height),
                                                             Image.Resampling.BILINEAR))
        return _shift_columns(atlas, spine_column(image) - width // 2)

    def segment(self, image: GrayImage) -> BoolMask:
        return self.probability(image) >= self.threshold
