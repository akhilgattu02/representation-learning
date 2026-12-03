from pathlib import Path

import pytest

from simclr_cxr.config import INPUT_SIZE, MODEL_KINDS, VARIANTS, Paths, parse_variant
from simclr_cxr.domain import CLASS_NAMES, Label, Region


def test_labels_and_class_names():
    assert [int(label) for label in Label] == [0, 1]
    assert Label.PNEUMONIA.display == "pneumonia"
    assert CLASS_NAMES == ("normal", "pneumonia")


def test_region_to_dict_lists_coordinates():
    r = Region("left lower zone", (1, 2, 5, 6), 0.1, 0.9, contours=(((1.0, 2.0), (3.0, 4.0)),))
    assert r.to_dict() == {"zone": "left lower zone", "bbox": [1, 2, 5, 6], "area_fraction": 0.1,
                           "peak_activation": 0.9, "contours": [[[1.0, 2.0], [3.0, 4.0]]]}


@pytest.mark.parametrize("bbox, area, peak, match", [
    ((5, 0, 5, 3), 0.1, 0.5, "empty bounding box"),
    ((0, 0, 2, 2), 1.5, 0.5, "area_fraction"),
    ((0, 0, 2, 2), 0.1, -0.1, "peak_activation"),
])
def test_region_validates_its_fields(bbox, area, peak, match):
    with pytest.raises(ValueError, match=match):
        Region("z", bbox, area, peak)


def test_config_constants_and_parse_variant():
    assert VARIANTS == ("scratch", "library") and MODEL_KINDS == ("classifier", "probe")
    assert INPUT_SIZE == 64
    assert parse_variant("library") == "library"
    with pytest.raises(ValueError, match="unknown variant"):
        parse_variant("nope")


def test_paths_layout():
    p = Paths(checkpoints=Path("ck"), logs=Path("lg"))
    assert p.checkpoint_dir("scratch") == Path("ck/scratch")
    assert p.log_dir("library") == Path("lg/library")
    assert p.model_checkpoint("scratch", "probe") == Path("ck/scratch/linear_probe.ckpt")
    assert p.model_checkpoint("scratch", "classifier") == Path("ck/scratch/classifier.ckpt")
    assert Paths().data_root == Path("data")
