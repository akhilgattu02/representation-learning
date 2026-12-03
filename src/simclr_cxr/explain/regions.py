"""Turn an evidence map into outlined, named regions inside the lung field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import measure

from ..domain import BoolMask, FloatMap, Polygon, Region


def _check_same_shape(cam: FloatMap, lung_field: BoolMask) -> None:
    if cam.ndim != 2 or cam.shape != lung_field.shape:
        raise ValueError(f"cam {cam.shape} and lung field {lung_field.shape} must be the same "
                         "2-D shape")


def lung_zone(cx: float, cy: float, width: int, height: int) -> str:
    """Name the zone containing (cx, cy) on a PA/AP radiograph.

    Radiographs are viewed as if facing the patient, so the image's left half is the patient's
    right lung. A narrow central band is reported as the mediastinum.
    """
    if abs(cx - width / 2) < 0.1 * width:
        side = "central (mediastinum)"
    else:
        side = "right" if cx < width / 2 else "left"
    third = ("upper", "middle", "lower")[min(int(3 * cy / height), 2)]
    return f"{side} {third} zone"


def evidence_in_lungs(cam: FloatMap, lung_field: BoolMask) -> float:
    """Share of the map's total evidence that lies inside the lung field (1.0 if it is empty).

    Low values mean the model is looking somewhere other than the lungs (heart, labels, edges),
    so its prediction should be trusted less.
    """
    _check_same_shape(cam, lung_field)
    total = float(cam.sum())
    return 1.0 if total <= 0 else float(cam[lung_field].sum()) / total


def outline(mask: BoolMask) -> tuple[Polygon, ...]:
    """Closed outlines of a binary mask, as (x, y) pixel coordinates."""
    padded = np.pad(mask.astype(np.float64), 1)  # so areas touching the edge still close
    return tuple(tuple((float(c - 1), float(r - 1)) for r, c in contour)
                 for contour in measure.find_contours(padded, 0.5))


class LungRegionExtractor:
    """Connected areas where the evidence, rescaled to its maximum *inside the lungs*, is at or
    above `threshold`; evidence outside the lung field is ignored. Specks smaller than
    `min_area_fraction` of the image are dropped."""

    def __init__(self, threshold: float = 0.5, min_area_fraction: float = 0.01) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        if not 0.0 <= min_area_fraction < 1.0:
            raise ValueError(f"min_area_fraction must be in [0, 1), got {min_area_fraction}")
        self.threshold, self.min_area_fraction = threshold, min_area_fraction

    def extract(self, cam: FloatMap, lung_field: BoolMask) -> list[Region]:
        _check_same_shape(cam, lung_field)
        inside = np.where(lung_field, cam, 0.0)
        peak = float(inside.max())
        if peak <= 0:
            return []
        inside = inside / peak
        height, width = cam.shape
        labels, _ = ndimage.label(inside >= self.threshold)
        regions = []
        for i, found in enumerate(ndimage.find_objects(labels), start=1):
            if found is None:  # pragma: no cover - labels are consecutive, so never empty
                continue
            ys, xs = found
            mask = labels == i
            area = float(mask.sum()) / cam.size
            if area < self.min_area_fraction:
                continue
            cy, cx = ndimage.center_of_mass(inside * mask)
            regions.append(Region(zone=lung_zone(float(cx), float(cy), width, height),
                                  bbox=(xs.start, ys.start, xs.stop, ys.stop),
                                  area_fraction=round(area, 4),
                                  peak_activation=round(float(inside[mask].max()), 4),
                                  contours=outline(mask)))
        return sorted(regions, key=lambda r: -r.peak_activation)
