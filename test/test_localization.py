import numpy as np
import pytest

from simclr_cxr.evaluation import Region, find_regions, lung_zone


@pytest.mark.parametrize("cx, cy, expected", [
    (10, 5, "right upper zone"),  # image left = patient's right
    (54, 32, "left middle zone"),
    (32, 50, "central (mediastinum) lower zone"),
    (10, 64, "right lower zone"),  # bottom edge clamps to the lower third
])
def test_lung_zone(cx, cy, expected):
    assert lung_zone(cx, cy, 64, 64) == expected


def test_find_regions_sorted_by_peak_and_drops_specks():
    cam = np.zeros((64, 64))
    cam[40:50, 5:15] = 0.7   # right lower, weaker
    cam[5:15, 45:60] = 0.95  # left upper, stronger
    cam[30, 30] = 1.0        # single-pixel speck, below min area
    regions = find_regions(cam, threshold=0.5)
    assert [r.zone for r in regions] == ["left upper zone", "right lower zone"]
    top = regions[0]
    assert top.bbox == (45, 5, 60, 15)
    assert top.peak_activation == 0.95
    assert top.area_fraction == pytest.approx(150 / 4096, abs=1e-4)
    assert top.to_dict()["zone"] == "left upper zone"


def test_find_regions_empty_when_nothing_crosses_threshold():
    assert find_regions(np.full((8, 8), 0.2)) == []


def test_region_is_a_plain_record():
    r = Region("right upper zone", (0, 0, 2, 2), 0.1, 0.9)
    assert r.to_dict() == {"zone": "right upper zone", "bbox": (0, 0, 2, 2),
                           "area_fraction": 0.1, "peak_activation": 0.9}
