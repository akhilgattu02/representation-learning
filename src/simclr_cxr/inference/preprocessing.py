"""Turn an uploaded or on-disk image into the model's input."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import INPUT_SIZE
from ..data.transforms import ImageTransform
from ..domain import GrayImage

MAX_PIXELS = 40_000_000  # refuse decompression bombs well before PIL's own limit


class InvalidImageError(ValueError):
    """The input is not a readable image."""


def decode_image(source: bytes | str | Path | Image.Image) -> Image.Image:
    """Open bytes, a path or a PIL image, applying the EXIF orientation phones record."""
    if isinstance(source, Image.Image):
        image = source
    else:
        try:
            image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise InvalidImageError("not a readable image file (PNG, JPEG, ...)") from e
    if image.width * image.height > MAX_PIXELS:
        raise InvalidImageError(f"image too large: {image.width}x{image.height} pixels")
    if image.width < 1 or image.height < 1:  # pragma: no cover - PIL cannot open such files
        raise InvalidImageError("image is empty")
    return ImageOps.exif_transpose(image)


@dataclass(frozen=True)
class PreparedImage:
    original: Image.Image  # as decoded (any mode/size), for display and quality checks
    model_image: Image.Image  # grayscale, size x size
    tensor: torch.Tensor  # 1 x 1 x size x size, ready for the model

    @property
    def pixels(self) -> GrayImage:
        return np.asarray(self.model_image, dtype=np.uint8)


class XRayPreprocessor:
    """Grayscale, resize to the training resolution, then the variant's eval transform.

    PneumoniaMNIST images are whole radiographs squashed to a square, so uploads are resized
    the same way (no cropping).
    """

    def __init__(self, transform: ImageTransform, size: int = INPUT_SIZE) -> None:
        if size < 8:
            raise ValueError(f"size must be at least 8, got {size}")
        self.transform, self.size = transform, size

    def to_model_image(self, image: Image.Image) -> Image.Image:
        gray = image.convert("L")
        if gray.size != (self.size, self.size):
            gray = gray.resize((self.size, self.size), Image.Resampling.BICUBIC)
        return gray

    def prepare(self, source: bytes | str | Path | Image.Image) -> PreparedImage:
        original = decode_image(source)
        model_image = self.to_model_image(original)
        return PreparedImage(original, model_image, self.transform(model_image).unsqueeze(0))
