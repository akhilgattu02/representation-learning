import numpy as np
import pytest
import torch
from PIL import Image

from simclr_cxr.anatomy import AtlasLungSegmenter
from simclr_cxr.data import (CLASS_NAMES, JointAugment, LungMaskDataset, SimCLRTransform,
                             XRayDataModule, XRayDataset, eval_transform, get_transforms,
                             raw_dataset)

from .conftest import SPLIT_SIZES


@pytest.fixture
def image():
    return Image.new("L", (64, 64), color=128)


def test_simclr_transform_returns_two_different_views(image):
    torch.manual_seed(0)
    v1, v2 = SimCLRTransform(64)(Image.effect_noise((64, 64), 40))
    assert v1.shape == v2.shape == (1, 64, 64)
    assert not torch.equal(v1, v2)


def test_eval_transform_normalizes_to_minus_one_one(image):
    x = eval_transform()(image)
    assert x.shape == (1, 64, 64)
    assert torch.allclose(x, torch.full_like(x, 128 / 255 * 2 - 1), atol=1e-6)


@pytest.mark.parametrize("variant", ["scratch", "library"])
def test_get_transforms_variants(variant, image):
    two_view, ev = get_transforms(variant)
    v1, v2 = two_view(image)
    assert v1.shape == v2.shape == ev(image).shape == (1, 64, 64)


def test_library_eval_transform_is_unnormalized(image):
    _, ev = get_transforms("library")
    assert ev(image).min() >= 0


def test_get_transforms_rejects_unknown_variant():
    with pytest.raises(ValueError, match="unknown variant"):
        get_transforms("nope")  # type: ignore[arg-type]


def test_joint_augment_moves_image_and_mask_together():
    torch.manual_seed(0)
    image = torch.zeros(1, 64, 64)
    image[:, 10:30, 5:25] = 1.0
    mask = (image > 0).float()
    for _ in range(5):
        out_image, out_mask = JointAugment()(image, mask)
        assert out_image.shape == out_mask.shape == (1, 64, 64)
        assert type(out_image) is torch.Tensor and type(out_mask) is torch.Tensor
        assert set(out_mask.unique().tolist()) <= {0.0, 1.0}  # masks are not interpolated
        assert ((out_image > 0.5) == (out_mask > 0.5)).float().mean() > 0.97


def test_dataset_yields_transformed_image_and_int_label():
    ds = XRayDataset("test", "data", 64, eval_transform())
    x, y = ds[1]
    assert len(ds) == SPLIT_SIZES["test"]
    assert x.shape == (1, 64, 64) and isinstance(y, int)
    assert ds.labels[:4] == [0, 1, 0, 1]
    assert CLASS_NAMES == ("normal", "pneumonia")
    assert ds.raw_image(0).size == (64, 64)
    assert isinstance(raw_dataset("val", "data")[0][0], Image.Image)


@pytest.mark.parametrize("augment", [None, JointAugment()])
def test_lung_mask_dataset_yields_image_label_and_mask(augment):
    ds = LungMaskDataset(raw_dataset("val", "data"), eval_transform(),
                         AtlasLungSegmenter.default(), augment)
    x, y, mask = ds[3]
    assert len(ds) == SPLIT_SIZES["val"] and ds.labels == raw_dataset("val", "data").labels
    assert x.shape == mask.shape == (1, 64, 64) and y == 1
    assert 0.2 < mask.mean() < 0.6
    if augment is None:
        assert mask[0, 32, 18] == 1 and mask[0, 32, 32] == 0


def test_contrastive_datamodule_gives_two_views_and_drops_last():
    dm = XRayDataModule(batch_size=5, mode="contrastive")
    dm.setup()
    (x1, x2), y = next(iter(dm.train_dataloader()))
    assert x1.shape == x2.shape == (5, 1, 64, 64) and y.shape == (5,)
    assert dm.train_dataloader().drop_last
    for loader in (dm.val_dataloader(), dm.test_dataloader()):
        (v1, _), _ = next(iter(loader))
        assert v1.shape[1:] == (1, 64, 64) and not loader.drop_last


def test_eval_datamodule_gives_single_images_and_keeps_all():
    dm = XRayDataModule(batch_size=5, mode="eval", variant="library")
    dm.setup()
    x, _ = next(iter(dm.test_dataloader()))
    assert x.shape == (5, 1, 64, 64)
    assert not dm.train_dataloader().drop_last


def test_lung_datamodule_batches_masks():
    dm = XRayDataModule(batch_size=4, mode="lung", segmenter=AtlasLungSegmenter.default())
    dm.setup()
    x, y, mask = next(iter(dm.train_dataloader()))
    assert x.shape == mask.shape == (4, 1, 64, 64) and y.shape == (4,)
    assert dm.train_ds.augment is not None and dm.test_ds.augment is None


def test_lung_datamodule_requires_a_segmenter():
    with pytest.raises(ValueError, match="segmenter"):
        XRayDataModule(mode="lung")


def test_datamodule_persistent_workers_only_with_workers():
    dm = XRayDataModule(num_workers=2)
    dm.setup()
    assert dm.train_dataloader().persistent_workers
    dm.num_workers = 0
    assert not dm.train_dataloader().persistent_workers


def test_raw_images_are_uint8_grayscale():
    assert np.asarray(raw_dataset("test", "data").raw_image(0)).dtype == np.uint8
