"""Turn a Grad-CAM map into named regions of interest on a frontal chest X-ray.

The classifier only predicts normal vs. pneumonia; these regions are where its evidence for
pneumonia is concentrated, not segmented lesions.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Region:
    zone: str  # e.g. "right lower zone" (patient's side)
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels, end-exclusive
    area_fraction: float  # share of the image covered by the region
    peak_activation: float  # max Grad-CAM value inside the region, in [0, 1]

    def to_dict(self):
        return asdict(self)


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


def find_regions(cam: np.ndarray, threshold: float = 0.5,
                 min_area_fraction: float = 0.01) -> list[Region]:
    """Connected regions where `cam >= threshold`, strongest first; tiny specks are dropped."""
    height, width = cam.shape
    labels, _ = ndimage.label(cam >= threshold)
    regions = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), start=1):
        mask = labels == i
        area = float(mask.sum()) / cam.size
        if area < min_area_fraction:
            continue
        cy, cx = ndimage.center_of_mass(cam * mask)
        regions.append(Region(zone=lung_zone(cx, cy, width, height),
                              bbox=(xs.start, ys.start, xs.stop, ys.stop),
                              area_fraction=round(area, 4),
                              peak_activation=round(float(cam[mask].max()), 4)))
    return sorted(regions, key=lambda r: -r.peak_activation)
