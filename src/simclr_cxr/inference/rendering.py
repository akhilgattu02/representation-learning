"""Pixel output for the web UI: a transparent evidence heatmap to lay over the X-ray."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from ..domain import BoolMask, FloatMap

HEAT_RGB = (237, 161, 0)  # amber, matching the report figures


def heatmap_png(evidence: FloatMap, lung_field: BoolMask, size: int = 256) -> bytes:
    """RGBA PNG (size x size) of the evidence inside the lung field; opacity = strength."""
    if evidence.shape != lung_field.shape:
        raise ValueError(f"evidence {evidence.shape} and lung field {lung_field.shape} differ")
    inside = np.where(lung_field, np.clip(evidence, 0.0, 1.0), 0.0)
    peak = float(inside.max())
    alpha = (inside / peak if peak > 0 else inside) * 200
    rgba = np.zeros((*inside.shape, 4), dtype=np.uint8)
    rgba[..., :3] = HEAT_RGB
    rgba[..., 3] = alpha.astype(np.uint8)
    image = Image.fromarray(rgba).resize((size, size), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")
