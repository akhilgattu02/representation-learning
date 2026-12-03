import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from simclr_cxr.anatomy import AtlasLungSegmenter
from simclr_cxr.config import Paths
from simclr_cxr.data import eval_transform
from simclr_cxr.domain import Label
from simclr_cxr.explain import LungRegionExtractor
from simclr_cxr.inference import (DISCLAIMER, AspectRatioCheck, CollageCheck, ColourCheck,
                                  CompositeQualityCheck, InvalidImageError, LungContrastCheck,
                                  ModelSpec, PneumoniaDetectionService, ResolutionCheck,
                                  XRayPreprocessor, build_service, data_url, decode_image,
                                  default_quality_check, heatmap_png, load_model, resolve_model)
from simclr_cxr.inference import preprocessing
from simclr_cxr.models import LinearProbe, LungGuidedClassifier

from .conftest import synthetic_chest


def _png_bytes(image: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


# ---- preprocessing ---------------------------------------------------------------------------


def test_decode_image_from_bytes_path_and_pil(tmp_path, chest):
    pil = Image.fromarray(chest)
    pil.save(tmp_path / "x.png")
    for source in (_png_bytes(pil), tmp_path / "x.png", str(tmp_path / "x.png"), pil):
        assert np.array_equal(np.asarray(decode_image(source)), chest)


def test_decode_image_applies_exif_orientation():
    image = Image.new("L", (40, 20), 10)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    assert decode_image(_png_bytes(image, "JPEG", exif=exif)).size == (20, 40)


def test_decode_image_rejects_non_images_and_huge_images(monkeypatch):
    with pytest.raises(InvalidImageError, match="not a readable image"):
        decode_image(b"definitely not an image")
    monkeypatch.setattr(preprocessing, "MAX_PIXELS", 100)
    with pytest.raises(InvalidImageError, match="too large"):
        decode_image(Image.new("L", (20, 20)))


def test_preprocessor_converts_resizes_and_normalizes(chest):
    pre = XRayPreprocessor(eval_transform())
    big_rgb = Image.fromarray(np.kron(chest, np.ones((4, 4), np.uint8))).convert("RGB")
    prepared = pre.prepare(big_rgb)
    assert prepared.original.size == (256, 256) and prepared.model_image.mode == "L"
    assert prepared.model_image.size == (64, 64) and prepared.pixels.dtype == np.uint8
    assert prepared.tensor.shape == (1, 1, 64, 64) and prepared.tensor.min() >= -1
    same = pre.prepare(Image.fromarray(chest))
    assert np.array_equal(same.pixels, chest)


def test_preprocessor_rejects_tiny_sizes():
    with pytest.raises(ValueError, match="at least 8"):
        XRayPreprocessor(eval_transform(), size=4)


# ---- quality checks --------------------------------------------------------------------------


def test_colour_check(chest):
    gray = Image.fromarray(chest)
    assert ColourCheck().check(gray) == []
    assert ColourCheck().check(gray.convert("RGB")) == []
    coloured = Image.new("RGB", (64, 64), (200, 40, 40))
    assert "colour" in ColourCheck().check(coloured)[0]


def test_aspect_ratio_check():
    assert AspectRatioCheck().check(Image.new("L", (100, 120))) == []
    assert "longer on one side" in AspectRatioCheck().check(Image.new("L", (300, 100)))[0]
    with pytest.raises(ValueError, match="max_ratio"):
        AspectRatioCheck(0.5)


def test_resolution_check():
    assert ResolutionCheck().check(Image.new("L", (64, 64))) == []
    assert "32x40" in ResolutionCheck().check(Image.new("L", (32, 40)))[0]


def test_lung_contrast_check():
    check = LungContrastCheck(AtlasLungSegmenter.default())
    normal_chest = Image.fromarray(synthetic_chest(np.random.default_rng(0), pneumonia=False))
    assert check.ratio(normal_chest) < 0.9 and check.check(normal_chest) == []
    inverted = Image.fromarray(255 - np.asarray(normal_chest))
    assert "not darker" in check.check(inverted)[0]


def test_lung_contrast_without_lungs_is_flagged(chest):
    class NoLungs:
        def segment(self, image):
            return np.zeros(image.shape, dtype=bool)

    assert LungContrastCheck(NoLungs()).ratio(Image.fromarray(chest)) == float("inf")


def test_composite_and_default_checks():
    class Says:
        def __init__(self, *words):
            self.words = list(words)

        def check(self, image):
            return self.words

    assert CompositeQualityCheck([Says("a"), Says(), Says("b", "c")]).check(None) == ["a", "b", "c"]
    names = [type(c).__name__ for c in default_quality_check(AtlasLungSegmenter.default()).checks]
    assert names == ["ColourCheck", "AspectRatioCheck", "CollageCheck", "ResolutionCheck",
                     "LungContrastCheck"]


# ---- the service, with fake collaborators ----------------------------------------------------


class FakeExplainer:
    def __init__(self, p_pneumonia: float, cam: np.ndarray):
        self.p, self.cam, self.calls = p_pneumonia, cam, []

    def explain(self, x, target=Label.PNEUMONIA):
        self.calls.append((tuple(x.shape), target))
        return self.cam, np.array([1 - self.p, self.p])


class LeftLung:
    def segment(self, image):
        mask = np.zeros(image.shape, dtype=bool)
        mask[10:56, 6:26] = True
        return mask


class NoWarnings:
    def check(self, image):
        return []


def _service(p: float, cam: np.ndarray, threshold: float = 0.5) -> PneumoniaDetectionService:
    return PneumoniaDetectionService(
        preprocessor=XRayPreprocessor(eval_transform()), explainer=FakeExplainer(p, cam),
        segmenter=LeftLung(), region_extractor=LungRegionExtractor(), quality_check=NoWarnings(),
        device=torch.device("cpu"), model_name="fake model", threshold=threshold)


@pytest.fixture
def lung_cam():
    cam = np.zeros((64, 64), dtype=np.float32)
    cam[40:50, 10:20] = 1.0
    return cam


def test_service_reports_regions_for_pneumonia(chest, lung_cam):
    service = _service(0.9, lung_cam)
    result = service.detect(Image.fromarray(chest))
    assert service.explainer.calls == [((1, 1, 64, 64), Label.PNEUMONIA)]
    assert result.label == Label.PNEUMONIA and result.probability == pytest.approx(0.9)
    assert [r.zone for r in result.regions] == ["right lower zone"]
    assert result.evidence_in_lungs == 1.0 and result.warnings == ()
    assert np.array_equal(result.model_image, chest) and result.grid_size == 64

    payload = result.to_dict()
    json.dumps(payload)  # JSON-safe
    assert payload["label"] == "pneumonia" and payload["probability_pneumonia"] == 0.9
    assert payload["probabilities"] == {"normal": 0.1, "pneumonia": 0.9}
    assert payload["disclaimer"] == DISCLAIMER and payload["grid_size"] == 64
    points = np.array(payload["regions"][0]["contours"][0])
    assert points.min() >= -0.01 and points.max() <= 1.01  # normalized
    assert payload["regions"][0]["bbox"] == [10, 40, 20, 50]  # model-grid pixels
    assert len(payload["lung_field_outline"]) == 1


def test_service_has_no_regions_for_normal(chest, lung_cam):
    result = _service(0.2, lung_cam).detect(Image.fromarray(chest))
    assert result.label == Label.NORMAL and result.regions == ()
    assert result.to_dict()["label"] == "normal"


def test_service_threshold_moves_the_decision(chest, lung_cam):
    assert _service(0.3, lung_cam, threshold=0.25).detect(Image.fromarray(chest)).label == \
        Label.PNEUMONIA
    with pytest.raises(ValueError, match="threshold"):
        _service(0.3, lung_cam, threshold=1.0)


def test_service_warns_when_evidence_is_outside_the_lungs(chest):
    cam = np.zeros((64, 64), dtype=np.float32)
    cam[25:40, 28:36] = 1.0  # heart
    cam[40:42, 10:12] = 0.2
    result = _service(0.95, cam).detect(Image.fromarray(chest))
    assert result.evidence_in_lungs < 0.5
    assert any("inside the lung fields" in w for w in result.warnings)


def test_service_rejects_unreadable_input(lung_cam):
    with pytest.raises(InvalidImageError):
        _service(0.5, lung_cam).detect(b"nope")


# ---- loading and the composition root, on the trained workspace ------------------------------


def test_resolve_model_prefers_classifier_and_falls_back_to_probe(tmp_path):
    paths = Paths(checkpoints=tmp_path)
    assert resolve_model(paths, "scratch").kind == "probe"
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "classifier.ckpt").touch()
    spec = resolve_model(paths, "scratch")
    assert spec.kind == "classifier" and spec.checkpoint == tmp_path / "scratch/classifier.ckpt"
    assert resolve_model(paths, "scratch", "probe").kind == "probe"
    explicit = resolve_model(paths, "library", "probe", tmp_path / "x.ckpt")
    assert explicit == ModelSpec("library", "probe", tmp_path / "x.ckpt")
    assert resolve_model(paths, "library", None, tmp_path / "y.ckpt").kind == "classifier"
    assert explicit.description == "SimCLR ResNet-18 + linear probe (library)"


def test_load_model_needs_the_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="python main.py train"):
        load_model(ModelSpec("scratch", "probe", tmp_path / "missing.ckpt"), torch.device("cpu"))


def test_load_model_restores_both_kinds(in_workspace):
    paths = Paths()
    probe = load_model(resolve_model(paths, "scratch", "probe"), torch.device("cpu"))
    classifier = load_model(resolve_model(paths, "library"), torch.device("cpu"))
    assert isinstance(probe, LinearProbe) and isinstance(classifier, LungGuidedClassifier)
    assert not classifier.training


def test_build_service_end_to_end(in_workspace, chest):
    service = build_service("scratch", device=torch.device("cpu"))
    assert service.model_name == "lung-guided fine-tuned SimCLR ResNet-18 (scratch)"
    result = service.detect(Image.fromarray(chest))
    assert 0 <= result.probability <= 1 and result.lung_field.shape == (64, 64)
    assert build_service("library", "probe").model_name.endswith("linear probe (library)")


# ---- rendering -------------------------------------------------------------------------------


def test_heatmap_png_is_transparent_outside_the_lungs(lung_cam):
    lungs = LeftLung().segment(np.zeros((64, 64)))
    image = Image.open(io.BytesIO(heatmap_png(lung_cam, lungs, size=128)))
    assert image.size == (128, 128) and image.mode == "RGBA"
    alpha = np.asarray(image)[..., 3]
    assert alpha[90, 30] > 150 and alpha[10, 120] == 0
    empty = Image.open(io.BytesIO(heatmap_png(np.zeros((64, 64)), lungs)))
    assert np.asarray(empty)[..., 3].max() == 0
    with pytest.raises(ValueError, match="differ"):
        heatmap_png(lung_cam, lungs[:10])


def test_data_url():
    assert data_url(b"\x89PNG") == "data:image/png;base64,iVBORw=="


def test_collage_check_spots_gutters(chest):
    single = Image.fromarray(np.kron(chest, np.ones((4, 4), np.uint8)))
    assert CollageCheck().check(single) == []
    collage = Image.new("L", (530, 256), 255)
    collage.paste(single, (0, 0))
    collage.paste(single, (274, 0))
    assert "several pictures" in CollageCheck().check(collage)[0]
    stacked = Image.new("L", (256, 530), 255)
    stacked.paste(single, (0, 0))
    stacked.paste(single, (0, 274))
    assert CollageCheck().check(stacked)
