import numpy as np
import pytest

from simclr_cxr.anatomy import (AtlasLungSegmenter, build_lung_atlas, dark_lung_mask, load_atlas,
                                save_atlas, spine_column)
from simclr_cxr.anatomy.lung_field import _shift_columns

from .conftest import synthetic_chest


def test_spine_column_finds_the_bright_midline(chest):
    assert abs(spine_column(chest) - 32) <= 2
    shifted = np.roll(chest, 6, axis=1)
    assert abs(spine_column(shifted) - 38) <= 2


def test_non_2d_images_are_rejected():
    with pytest.raises(ValueError, match="2-D"):
        spine_column(np.zeros((4, 4, 3), dtype=np.uint8))


def test_dark_lung_mask_finds_two_lungs_and_ignores_corner_air(chest):
    chest = chest.copy()
    chest[:6, :6] = 0  # air in the top-left corner, darker than the lungs
    mask = dark_lung_mask(chest)
    assert mask is not None and 0.15 < mask.mean() < 0.55
    assert not mask[:6, :6].any()
    assert mask[32, 20] and mask[32, 44] and not mask[32, 32]


def test_dark_lung_mask_rejects_implausible_images(chest):
    one_lung = chest.copy()
    one_lung[:, 34:] = 175
    assert dark_lung_mask(one_lung) is None
    huge = np.full((64, 64), 200, dtype=np.uint8)
    huge[:, 2:30] = huge[:, 34:62] = 40  # "lungs" covering most of the image
    assert dark_lung_mask(huge) is None


def test_shift_columns_fills_with_zeros():
    a = np.arange(12, dtype=np.float32).reshape(3, 4) + 1
    assert (_shift_columns(a, 1)[:, 0] == 0).all() and (_shift_columns(a, 1)[:, 1:] == a[:, :3]).all()
    assert (_shift_columns(a, -2)[:, 2:] == 0).all() and (_shift_columns(a, -2)[:, :2] == a[:, 2:]).all()
    assert (_shift_columns(a, 0) == a).all()


def test_build_lung_atlas_averages_usable_masks():
    rng = np.random.default_rng(0)
    images = [synthetic_chest(rng) for _ in range(4)] + [np.full((64, 64), 128, np.uint8)]
    atlas = build_lung_atlas(images)
    assert atlas.shape == (64, 64) and atlas.dtype == np.float32
    assert atlas[32, 20] == pytest.approx(1.0) and atlas[32, 32] == 0.0


def test_build_lung_atlas_needs_one_usable_image():
    with pytest.raises(ValueError, match="no image"):
        build_lung_atlas([np.full((64, 64), 128, np.uint8)])


def test_packaged_atlas_and_round_trip(tmp_path):
    atlas = load_atlas()
    assert atlas.shape == (64, 64) and 0 <= atlas.min() and atlas.max() <= 1
    assert atlas[:, 30:34].max() < 0.2  # the mediastinum is not lung
    path = save_atlas(atlas, tmp_path / "sub" / "a.npy")
    assert np.array_equal(load_atlas(path), atlas)


def test_segmenter_follows_the_spine_and_resizes(chest):
    seg = AtlasLungSegmenter.default()
    mask = seg.segment(chest)
    assert mask.shape == chest.shape and mask.dtype == bool
    assert mask[32, 18] and mask[32, 46] and not mask[32, 32]
    big = np.kron(chest, np.ones((2, 2), dtype=np.uint8))
    assert seg.segment(big).shape == (128, 128)
    assert seg.probability(chest).max() <= 1


@pytest.mark.parametrize("atlas, threshold, match", [
    (np.zeros((2, 2, 2)), 0.5, "2-D"), (np.zeros((4, 4)), 1.0, "threshold"),
])
def test_segmenter_validates_arguments(atlas, threshold, match):
    with pytest.raises(ValueError, match=match):
        AtlasLungSegmenter(atlas, threshold)
