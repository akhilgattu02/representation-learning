import numpy as np
import pandas as pd
import pytest

from simclr_cxr.domain import Region
from simclr_cxr.evaluation import RunLog
from simclr_cxr.inference import DetectionResult
from simclr_cxr.visualization import (plot_contrastive_accuracy, plot_inference_grid,
                                      plot_label_efficiency, plot_loss_curves,
                                      plot_prediction_report, plot_roc, plot_sample_prediction,
                                      plot_tsne)
from simclr_cxr.visualization.style import bare, plt

VARIANTS = ("scratch", "library")


def _png(path):
    assert path.exists() and path.read_bytes()[:4] == b"\x89PNG"


def _run(prefix, n=4, test_loss=1.05):
    ep = pd.DataFrame({f"{prefix}_train/loss": np.linspace(2, 1, n),
                       f"{prefix}_val/loss": np.linspace(2.2, 1.1, n),
                       f"{prefix}_val/auroc": np.linspace(0.6, 0.9, n),
                       f"{prefix}_val/contrastive_acc": np.linspace(0.1, 0.8, n)})
    return RunLog(epochs=ep, test={} if test_loss is None else {f"{prefix}_test/loss": test_loss})


@pytest.mark.parametrize("test_loss", [1.05, 3.0, None])  # below / above val curve, missing
def test_plot_loss_curves(tmp_path, test_loss):
    runs = {v: {"pretrain": _run("pretrain", test_loss=test_loss),
                "probe": _run("probe", test_loss=test_loss)} for v in VARIANTS}
    plot_loss_curves(runs, tmp_path / "loss.png")
    _png(tmp_path / "loss.png")


def test_comparison_plots(tmp_path):
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 15)
    plot_contrastive_accuracy({v: _run("pretrain").epochs for v in VARIANTS}, tmp_path / "c.png")
    probs = {v: np.clip(y * 0.6 + rng.random(30) * 0.4, 0, 1) for v in VARIANTS}
    plot_roc(y, probs, tmp_path / "roc.png")
    eff = {v: {0.1: (0.9, 0.02), 1.0: (0.97, 0.0)} for v in VARIANTS}
    plot_label_efficiency(eff, 100, tmp_path / "eff.png")
    plot_tsne({v: rng.normal(size=(30, 8)) + y[:, None] for v in VARIANTS}, y, tmp_path / "t.png")
    images = {j: rng.integers(0, 255, (64, 64)).astype(np.uint8) for j in range(7)}
    plot_inference_grid(images, list(range(7)), y, probs, tmp_path / "grid.png")
    for name in ("c", "roc", "eff", "t", "grid"):
        _png(tmp_path / f"{name}.png")


def test_bare_removes_ticks_and_spines():
    fig, ax = plt.subplots()
    bare(ax)
    assert not ax.get_xticks().size and not any(s.get_visible() for s in ax.spines.values())
    plt.close(fig)


@pytest.mark.parametrize("label", [0, 1])
def test_plot_sample_prediction(tmp_path, label):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 64)).astype(np.uint8)
    out = {v: dict(views=(rng.random((64, 64)), rng.random((64, 64))), cam=rng.random((64, 64)),
                   probs=np.array([0.2, 0.8])) for v in VARIANTS}
    plot_sample_prediction(img, 3, label, out, tmp_path / "s.png")
    _png(tmp_path / "s.png")


@pytest.mark.parametrize("p, n_regions, warnings", [
    (0.9, 7, ("short warning", "a much longer warning " * 6)),  # > 5 regions -> "... and 2 more"
    (0.9, 0, ()),  # pneumonia but no single area stands out
    (0.2, 0, ()),  # normal
])
def test_plot_prediction_report(tmp_path, p, n_regions, warnings):
    rng = np.random.default_rng(0)
    lungs = np.zeros((64, 64), dtype=bool)
    lungs[10:56, 6:26] = lungs[10:56, 38:58] = True
    regions = tuple(Region("right lower zone", (2 * i, 2 * i + 1, 2 * i + 6, 2 * i + 6), 0.02,
                           0.9 - i / 20, contours=(((2.0 * i, 2.0 * i + 1), (2.0 * i + 5, 2.0 * i + 1),
                                                    (2.0 * i + 5, 2.0 * i + 5)),))
                    for i in range(n_regions))
    result = DetectionResult(probability=p, threshold=0.5, probabilities=np.array([1 - p, p]),
                             regions=regions, lung_field=lungs, evidence=rng.random((64, 64)),
                             evidence_in_lungs=0.8, warnings=warnings, model="m", grid_size=64,
                             model_image=rng.integers(0, 255, (64, 64)).astype(np.uint8))
    plot_prediction_report(result, "report", tmp_path / "r.png")
    _png(tmp_path / "r.png")
