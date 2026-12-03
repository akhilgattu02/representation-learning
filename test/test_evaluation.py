import math

import numpy as np
import pandas as pd
import pytest
import torch

from simclr_cxr.data import XRayDataset, eval_transform
from simclr_cxr.evaluation import (classification_metrics, extract_features, knn_accuracy,
                                   label_efficiency, load_run, localization_report,
                                   sample_indices)
from simclr_cxr.models import LinearProbe


def test_classification_metrics_known_values():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert m == pytest.approx({"accuracy": 0.75, "precision": 2 / 3, "recall_sensitivity": 1.0,
                               "specificity": 0.5, "f1": 0.8, "auroc": 1.0})


def test_classification_metrics_single_class_has_nan_auroc():
    assert math.isnan(classification_metrics([1, 1], [1, 0], [0.9, 0.2])["auroc"])


@pytest.mark.parametrize("n", [10, 7])
def test_sample_indices_is_balanced_unique_and_seeded(n):
    labels = np.array([0, 1] * 20)
    idx = sample_indices(labels, n, seed=3)
    assert len(set(idx)) == n
    assert (labels[idx] == 0).sum() == n // 2
    assert np.array_equal(idx, sample_indices(labels, n, seed=3))


def test_sample_indices_needs_one_per_class():
    with pytest.raises(ValueError, match="num_images"):
        sample_indices([0, 1], 1, seed=0)


def test_extract_features_shapes_and_probabilities():
    ds = XRayDataset("test", "data", 64, eval_transform())
    feats, probs = extract_features(LinearProbe().eval(), ds, torch.device("cpu"), batch_size=10)
    assert feats.shape == (len(ds), 512) and probs.shape == (len(ds),)
    assert ((probs >= 0) & (probs <= 1)).all()


@pytest.fixture
def separable():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    # Classes point in orthogonal directions so cosine kNN separates them too
    f = rng.normal(size=(60, 4)) + 6 * np.eye(4)[y]
    return f, y


def test_knn_accuracy_caps_k_at_train_size(separable):
    f, y = separable
    assert knn_accuracy(f, y, f, y, k=20) == 1.0
    # Only 6 training points: k is capped to 6, every vote is a 3-3 tie -> class 0 everywhere
    assert knn_accuracy(f[:6], y[:6], f, y, k=20) == 0.5


def test_label_efficiency_reports_mean_and_std(separable):
    f, y = separable
    out = label_efficiency(f, y, f, y, fractions=(0.2, 1.0))
    assert set(out) == {0.2, 1.0}
    assert out[1.0] == (1.0, 0.0)
    assert 0.9 <= out[0.2][0] <= 1.0 and out[0.2][1] >= 0


class _FixedExplainer:
    """Puts all evidence on the left half (image columns < 32)."""

    def explain(self, x, target):
        cam = np.zeros((64, 64), dtype=np.float32)
        cam[:, :32] = 1.0
        return cam, np.array([0.5, 0.5])


class _HalfSegmenter:
    def __init__(self, cols):
        self.cols = cols

    def segment(self, image):
        mask = np.zeros(image.shape, dtype=bool)
        mask[:, :self.cols] = True
        return mask


def test_localization_report_aggregates_shares():
    samples = [(torch.zeros(1, 64, 64), np.zeros((64, 64), np.uint8))] * 3
    full = localization_report(_FixedExplainer(), _HalfSegmenter(64), samples, torch.device("cpu"))
    assert full.to_dict() == {"n_images": 3, "mean_in_lungs": 1.0, "median_in_lungs": 1.0,
                              "share_mostly_in_lungs": 1.0}
    quarter = localization_report(_FixedExplainer(), _HalfSegmenter(8), samples, torch.device("cpu"))
    assert quarter.mean_in_lungs == pytest.approx(0.25) and quarter.share_mostly_in_lungs == 0.0
    with pytest.raises(ValueError, match="no samples"):
        localization_report(_FixedExplainer(), _HalfSegmenter(8), [], torch.device("cpu"))


def _write_csv(path, df):
    path.mkdir(parents=True)
    df.to_csv(path / "metrics.csv", index=False)


def test_load_run_uses_latest_version_and_splits_test_metrics(tmp_path):
    run = tmp_path / "scratch" / "simclr_pretrain"
    _write_csv(run / "version_0", pd.DataFrame({"epoch": [0], "step": [1],
                                                 "pretrain_val/loss": [9.0]}))
    _write_csv(run / "version_10", pd.DataFrame({
        "epoch": [0, 0, 1, 1, np.nan],
        "step": [1, 1, 3, 3, 4],
        "pretrain_train/loss": [np.nan, 5.0, np.nan, 4.0, np.nan],
        "pretrain_val/loss": [5.5, np.nan, 4.5, np.nan, np.nan],
        "pretrain_test/loss": [np.nan, np.nan, np.nan, np.nan, 4.2],
        "pretrain_test/acc": [np.nan] * 5,
    }))
    log = load_run(tmp_path, "scratch", "pretrain")
    assert list(log.epochs.index) == [0, 1]
    assert list(log.epochs.columns) == ["pretrain_train/loss", "pretrain_val/loss"]
    assert log.epochs["pretrain_val/loss"].tolist() == [5.5, 4.5]
    assert log.test == {"pretrain_test/loss": 4.2}


def test_load_run_errors(tmp_path):
    with pytest.raises(ValueError, match="unknown stage"):
        load_run(tmp_path, "scratch", "nope")
    with pytest.raises(FileNotFoundError, match="no training logs"):
        load_run(tmp_path, "scratch", "probe")


def test_load_run_on_real_training_logs(in_workspace):
    probe = load_run("logs", "library", "probe")
    assert len(probe.epochs) == 2
    assert {"probe_test/loss", "probe_test/auroc", "probe_test/acc"} <= set(probe.test)
    assert "pretrain_test/loss" in load_run("logs", "scratch", "pretrain").test
    classifier = load_run("logs", "scratch", "classifier")
    assert {"classifier_test/auroc", "classifier_test/outside_lung"} <= set(classifier.test)
