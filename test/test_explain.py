import numpy as np
import pytest
import torch

from simclr_cxr.domain import Label
from simclr_cxr.explain import GradCAM, LungRegionExtractor, evidence_in_lungs, lung_zone, outline
from simclr_cxr.models import LinearProbe, LungGuidedClassifier


@pytest.mark.parametrize("model_cls", [LinearProbe, LungGuidedClassifier])
def test_grad_cam_is_normalized_and_leaves_no_hooks(model_cls):
    torch.manual_seed(0)
    model = model_cls().eval()
    cam, probs = GradCAM(model).explain(torch.randn(1, 1, 64, 64))
    assert cam.shape == (64, 64) and cam.dtype == np.float32
    assert 0 <= cam.min() and cam.max() <= 1
    assert probs.shape == (2,) and probs.sum() == pytest.approx(1, abs=1e-5)
    assert not model.cam_layer._forward_hooks


def test_grad_cam_for_normal_is_a_different_map():
    torch.manual_seed(1)
    probe = LinearProbe().eval()
    x = torch.randn(1, 1, 64, 64)
    pneumonia, _ = GradCAM(probe).explain(x, Label.PNEUMONIA)
    normal, _ = GradCAM(probe).explain(x, Label.NORMAL)
    assert not np.allclose(pneumonia, normal)


class _Boom(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError("boom")


def test_grad_cam_removes_hook_even_on_error():
    probe = LinearProbe()
    probe.head = _Boom()
    with pytest.raises(RuntimeError, match="boom"):
        GradCAM(probe).explain(torch.randn(1, 1, 64, 64))
    assert not probe.cam_layer._forward_hooks


def test_grad_cam_wants_one_image():
    with pytest.raises(ValueError, match="one image"):
        GradCAM(LinearProbe()).explain(torch.randn(2, 1, 64, 64))


@pytest.mark.parametrize("cx, cy, expected", [
    (10, 60, "right lower zone"), (54, 5, "left upper zone"), (32, 30, "central (mediastinum) middle zone"),
    (10, 64, "right lower zone"),
])
def test_lung_zone_uses_patient_sides(cx, cy, expected):
    assert lung_zone(cx, cy, 64, 64) == expected


def test_evidence_in_lungs():
    cam = np.zeros((4, 4))
    cam[0, 0], cam[3, 3] = 3.0, 1.0
    lungs = np.zeros((4, 4), dtype=bool)
    lungs[0, 0] = True
    assert evidence_in_lungs(cam, lungs) == pytest.approx(0.75)
    assert evidence_in_lungs(np.zeros((4, 4)), lungs) == 1.0
    with pytest.raises(ValueError, match="same 2-D shape"):
        evidence_in_lungs(cam, lungs[:2])


def test_outline_closes_shapes_touching_the_edge():
    mask = np.zeros((6, 6), dtype=bool)
    mask[0:3, 0:2] = True
    [polygon] = outline(mask)
    assert polygon[0] == polygon[-1]
    xs, ys = zip(*polygon)
    assert min(xs) == pytest.approx(-0.5) and max(xs) == pytest.approx(1.5)
    assert max(ys) == pytest.approx(2.5)
    assert outline(np.zeros((3, 3), dtype=bool)) == ()


@pytest.fixture
def lungs():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:56, 6:26] = mask[10:56, 38:58] = True
    return mask


def test_regions_ignore_evidence_outside_the_lungs(lungs):
    cam = np.zeros((64, 64))
    cam[25:40, 28:36] = 1.0  # "heart": strongest, but outside the lung field
    cam[40:50, 10:20] = 0.6  # right lower lung
    cam[15:22, 44:52] = 0.3  # left upper lung, weaker
    cam[30, 50] = 0.59  # a speck
    # Rescaled to the strongest evidence inside the lungs (0.6): left upper is 0.5, below 0.6
    regions = LungRegionExtractor(threshold=0.6).extract(cam, lungs)
    assert [r.zone for r in regions] == ["right lower zone"]
    [r] = regions
    assert r.peak_activation == 1.0 and r.bbox == (10, 40, 20, 50)
    assert r.area_fraction == pytest.approx(100 / 4096, abs=1e-4)
    assert len(r.contours) == 1 and len(r.contours[0]) > 4


def test_regions_sorted_by_strength_and_specks_dropped(lungs):
    cam = np.zeros((64, 64))
    cam[40:50, 10:20] = 0.7
    cam[15:25, 44:54] = 1.0
    cam[30, 12] = 0.9  # one-pixel speck
    regions = LungRegionExtractor(threshold=0.5, min_area_fraction=0.01).extract(cam, lungs)
    assert [r.zone for r in regions] == ["left upper zone", "right lower zone"]
    assert LungRegionExtractor(min_area_fraction=0.0).extract(cam, lungs)[1].bbox == (12, 30, 13, 31)


def test_no_regions_without_evidence_in_the_lungs(lungs):
    cam = np.zeros((64, 64))
    cam[25:40, 28:36] = 1.0
    assert LungRegionExtractor().extract(cam, lungs) == []


@pytest.mark.parametrize("kwargs, match", [({"threshold": 0}, "threshold"),
                                           ({"min_area_fraction": 1.0}, "min_area_fraction")])
def test_region_extractor_validates_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LungRegionExtractor(**kwargs)


def test_region_extractor_checks_shapes(lungs):
    with pytest.raises(ValueError, match="same 2-D shape"):
        LungRegionExtractor().extract(np.zeros((32, 32)), lungs)
