import pytest
import torch
from PIL import Image

from simclr_cxr.data import (CLASS_NAMES, SimCLRTransform, XRayDataModule, XRayDataset,
                             eval_transform, get_transforms)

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
        get_transforms("nope")


def test_dataset_yields_transformed_image_and_int_label():
    ds = XRayDataset("test", "data", 64, eval_transform())
    x, y = ds[1]
    assert len(ds) == SPLIT_SIZES["test"]
    assert x.shape == (1, 64, 64) and isinstance(y, int)
    assert ds.labels[:4] == [0, 1, 0, 1]
    assert CLASS_NAMES == ["normal", "pneumonia"]


def test_contrastive_datamodule_gives_two_views_and_drops_last():
    dm = XRayDataModule(batch_size=5, contrastive=True)
    dm.setup()
    (x1, x2), y = next(iter(dm.train_dataloader()))
    assert x1.shape == x2.shape == (5, 1, 64, 64) and y.shape == (5,)
    assert dm.train_dataloader().drop_last
    for loader in (dm.val_dataloader(), dm.test_dataloader()):
        (v1, _), _ = next(iter(loader))
        assert v1.shape[1:] == (1, 64, 64) and not loader.drop_last


def test_probe_datamodule_gives_single_images_and_keeps_all():
    dm = XRayDataModule(batch_size=5, contrastive=False, variant="library")
    dm.setup()
    x, _ = next(iter(dm.test_dataloader()))
    assert x.shape == (5, 1, 64, 64)
    assert not dm.train_dataloader().drop_last


def test_datamodule_persistent_workers_only_with_workers():
    dm = XRayDataModule(num_workers=2)
    dm.setup()
    assert dm.train_dataloader().persistent_workers
    dm.num_workers = 0
    assert not dm.train_dataloader().persistent_workers
