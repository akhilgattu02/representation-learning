"""End-to-end tests of the five console entry points on the synthetic dataset."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from simclr_cxr.cli import compare, infer, predict, train, visualize
from simclr_cxr.models import LinearProbe

CPU = ["--device", "cpu"]


def test_train_writes_checkpoints_and_logs(workspace):
    for v in ("scratch", "library"):
        ckpts = {p.name for p in (workspace / "checkpoints" / v).glob("*.ckpt")}
        assert "linear_probe.ckpt" in ckpts
        assert any(n.startswith("simclr-epoch=") for n in ckpts)
        for stage in ("simclr_pretrain", "linear_probe"):
            assert (workspace / "logs" / v / stage / "version_0" / "metrics.csv").exists()


def test_train_parse_args_defaults():
    args = train.parse_args([])
    assert (args.variant, args.pretrain_epochs, args.probe_epochs, args.batch_size) == \
        ("scratch", 50, 20, 256)


@pytest.mark.parametrize("variant", ["scratch", "library"])
def test_infer_logs_metrics(in_workspace, variant):
    m = infer.run(infer.parse_args(["--variant", variant, "--num-images", "6", *CPU]))
    assert set(m) == {"accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc"}
    text = Path(f"logs/{variant}/inference_metrics.log").read_text()
    assert "METRICS ON 6 IMAGES" in text and "FULL TEST SPLIT (24 images)" in text
    assert text.count("✓") + text.count("✗") == 6


def test_infer_main_and_default_paths(in_workspace, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = infer.parse_args([])
    assert args.checkpoint == "checkpoints/scratch/linear_probe.ckpt"
    assert args.log == "logs/scratch/inference_metrics.log" and args.device.type == "cpu"
    infer.main(["--log", "logs/custom.log", *CPU])
    assert "METRICS ON 10 IMAGES" in Path("logs/custom.log").read_text()


def test_compare_writes_results_tables_and_figures(in_workspace):
    results = compare.run(compare.parse_args(["--fractions", "0.25", "1.0", *CPU]))
    assert set(results) == {"scratch", "library", "random_init_baseline"}
    assert json.loads(Path("docs/results.json").read_text()).keys() == results.keys()
    assert set(results["scratch"]["label_efficiency_auroc"]) == {"0.25", "1.0"}
    assert "pretrain_test/loss" in results["library"]["pretrain"]["test"]
    log = Path("logs/comparison.log").read_text()
    assert "Random-init encoder" in log and "LogReg AUROC, 25% labels" in log
    for name in ("contrastive_accuracy", "roc_curves", "label_efficiency", "tsne",
                 "inference_samples"):
        assert Path(f"docs/figures/{name}.png").exists()


def test_compare_main_and_defaults(in_workspace, tmp_path):
    assert compare.parse_args([]).fractions == [0.01, 0.1, 1.0]
    compare.main(["--fractions", "1.0", "--docs-dir", str(tmp_path / "d"), *CPU])
    assert (tmp_path / "d" / "results.json").exists()
    assert compare.md_table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"


def test_visualize_default_images(in_workspace):
    written = visualize.run(visualize.parse_args(CPU))
    names = [p.name for p in written]
    assert names[0] == "loss_curves.png" and len(names) == 3
    assert all(p.exists() for p in written)


def test_visualize_main_with_explicit_indices(in_workspace, tmp_path, capsys):
    visualize.main(["--indices", "4", "--docs-dir", str(tmp_path), *CPU])
    assert (tmp_path / "figures" / "sample_prediction_4.png").exists()
    assert "sample_prediction_4.png" in capsys.readouterr().out


def test_visualize_default_indices_pick_one_per_class():
    labels = np.array([0, 1] * 10)
    pneu, normal = visualize.default_indices(labels)
    assert labels[pneu] == 1 and labels[normal] == 0


def test_visualize_parse_args_defaults():
    args = visualize.parse_args([])
    assert args.indices is None and isinstance(args.device, torch.device)


# ---- simclr-predict -------------------------------------------------------------------------


def test_load_xray_converts_and_resizes(tmp_path):
    rgb = tmp_path / "big.jpg"
    Image.new("RGB", (300, 240), (120, 60, 30)).save(rgb)
    small = tmp_path / "small.png"
    Image.new("L", (64, 64), 99).save(small)
    big_img, small_img = predict.load_xray(rgb), predict.load_xray(small)
    assert big_img.mode == small_img.mode == "L"
    assert big_img.size == small_img.size == (64, 64)
    assert small_img.getpixel((0, 0)) == 99


@pytest.mark.parametrize("probs, expected", [([0.2, 0.8], "pneumonia"), ([0.9, 0.1], "normal")])
def test_predict_image_reports_regions_only_for_pneumonia(monkeypatch, probs, expected):
    cam = np.zeros((64, 64))
    cam[40:56, 4:20] = 1.0
    monkeypatch.setattr(predict, "grad_cam", lambda *a, **k: (cam, np.array(probs)))
    out = predict.predict_image(LinearProbe(), Image.new("L", (64, 64)), "scratch", "cpu")
    assert out["prediction"] == expected
    zones = [r.zone for r in out["regions"]]
    assert zones == (["right lower zone"] if expected == "pneumonia" else [])


def test_predict_writes_report_png_and_json(in_workspace, tmp_path, capsys):
    img = tmp_path / "xray.png"
    Image.new("L", (128, 128), 140).save(img)
    reports = predict.run(predict.parse_args([str(img), "--variant", "library",
                                              "--out-dir", str(tmp_path / "out"), *CPU]))
    [report] = reports
    assert report["prediction"] in ("normal", "pneumonia")
    assert sum(report["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    saved = json.loads((tmp_path / "out" / "xray_prediction.json").read_text())
    assert saved == report
    assert (tmp_path / "out" / "xray_prediction.png").exists()
    assert "xray.png:" in capsys.readouterr().out


def test_predict_main_and_defaults(in_workspace, tmp_path):
    img = tmp_path / "a.png"
    Image.new("L", (64, 64), 30).save(img)
    args = predict.parse_args([str(img)])
    assert args.checkpoint == "checkpoints/scratch/linear_probe.ckpt"
    assert args.out_dir == Path("docs/figures/predictions/scratch") and args.threshold == 0.5
    predict.main([str(img), *CPU])
    assert Path("docs/figures/predictions/scratch/a_prediction.json").exists()
