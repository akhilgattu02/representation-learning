"""End-to-end tests of the console entry points on the synthetic dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from simclr_cxr import app
from simclr_cxr.cli import (build_atlas, common, compare, finetune, infer, predict, serve, train,
                            visualize)
from simclr_cxr.domain import Label
from simclr_cxr.training import TrainConfig, encoder_from_probe

from .conftest import synthetic_chest

CPU = ["--device", "cpu"]


# ---- training ------------------------------------------------------------------------------


def test_train_writes_checkpoints_and_logs(workspace):
    for v in ("scratch", "library"):
        ckpts = {p.name for p in (workspace / "checkpoints" / v).glob("*.ckpt")}
        assert {"linear_probe.ckpt", "classifier.ckpt"} <= ckpts
        assert any(n.startswith("simclr-epoch=") for n in ckpts)
        assert any(n.startswith("classifier-epoch=") for n in ckpts)
        for stage in ("simclr_pretrain", "linear_probe", "lung_guided_classifier"):
            assert (workspace / "logs" / v / stage / "version_0" / "metrics.csv").exists()


def test_train_parse_args_and_config():
    args = train.parse_args([])
    assert (args.variant, args.pretrain_epochs, args.probe_epochs, args.finetune_epochs,
            args.batch_size, args.skip_finetune) == ("scratch", 50, 20, 12, 256, False)
    cfg = train.config_from_args(train.parse_args(["--lung-penalty", "0.5", "--data-root", "d",
                                                   "--checkpoints-dir", "ck/debug"]))
    assert cfg.lung_penalty == 0.5 and cfg.paths.data_root == Path("d")
    assert cfg.paths.classifier_checkpoint("scratch") == Path("ck/debug/scratch/classifier.ckpt")
    assert cfg.paths.logs == Path("logs")
    with pytest.raises(SystemExit):
        train.parse_args(["--probe-epochs", "0"])


def test_train_can_skip_finetuning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train.main(["--pretrain-epochs", "1", "--probe-epochs", "1", "--batch-size", "8",
                "--accelerator", "cpu", "--skip-finetune"])
    assert (tmp_path / "checkpoints/scratch/linear_probe.ckpt").exists()
    assert not (tmp_path / "checkpoints/scratch/classifier.ckpt").exists()


@pytest.mark.parametrize("field, value", [("finetune_epochs", 0), ("num_workers", -1),
                                          ("lung_penalty", -0.1)])
def test_train_config_validates(field, value):
    with pytest.raises(ValueError, match=field):
        TrainConfig(**{field: value})


def test_finetune_from_existing_probe(in_workspace, tmp_path):
    out = finetune.run(finetune.parse_args(["--variant", "library", "--epochs", "1",
                                            "--batch-size", "8", "--accelerator", "cpu"]))
    assert out == Path("checkpoints/library/classifier.ckpt") and out.exists()
    finetune.main(["--init", "checkpoints/scratch/linear_probe.ckpt", "--epochs", "1",
                   "--batch-size", "8", "--accelerator", "cpu", "--lung-penalty", "0",
                   "--checkpoints-dir", str(tmp_path / "ck"), "--logs-dir", str(tmp_path / "lg")])
    assert (tmp_path / "ck/scratch/classifier.ckpt").exists()
    assert (tmp_path / "lg/scratch/lung_guided_classifier").is_dir()
    assert finetune.parse_args([]).init is None


def test_encoder_from_probe_needs_a_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="linear-probe"):
        encoder_from_probe(tmp_path / "missing.ckpt")


# ---- evaluation CLIs -----------------------------------------------------------------------


@pytest.mark.parametrize("variant, kind", [("scratch", "classifier"), ("library", "probe")])
def test_infer_logs_metrics_and_localization(in_workspace, variant, kind):
    m = infer.run(infer.parse_args(["--variant", variant, "--model", kind, "--num-images", "6",
                                    *CPU]))
    assert set(m) == {"accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc"}
    text = Path(f"logs/{variant}/inference_metrics.log").read_text()
    assert "METRICS ON 6 IMAGES" in text and "FULL TEST SPLIT (24 images)" in text
    assert "WHERE THE EVIDENCE IS: 12 pneumonia test images" in text
    assert text.count("✓") + text.count("✗") == 6
    assert ("lung-guided" in text) == (kind == "classifier")


def test_infer_main_and_default_paths(in_workspace, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = infer.parse_args([])
    assert args.kind is None and args.checkpoint is None
    assert args.log == Path("logs/scratch/inference_metrics.log") and args.device.type == "cpu"
    infer.main(["--log", "logs/custom.log", "--checkpoint",
                "checkpoints/scratch/classifier.ckpt", *CPU])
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


# ---- prediction, serving, atlas ------------------------------------------------------------


@pytest.fixture
def xray(tmp_path):
    path = tmp_path / "xray.png"
    big = np.kron(synthetic_chest(np.random.default_rng(5), pneumonia=True), np.ones((3, 3)))
    Image.fromarray(big.astype(np.uint8)).save(path)
    return path


def test_predict_writes_report_png_and_json(in_workspace, tmp_path, xray, capsys):
    reports = predict.run(predict.parse_args([str(xray), "--variant", "library", "--model",
                                              "probe", "--out-dir", str(tmp_path / "out"), *CPU]))
    [report] = reports
    assert report["label"] in ("normal", "pneumonia") and report["image"] == str(xray)
    assert sum(report["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert report["model"] == "SimCLR ResNet-18 + linear probe (library)"
    saved = json.loads((tmp_path / "out" / "xray_prediction.json").read_text())
    assert saved == report
    assert (tmp_path / "out" / "xray_prediction.png").exists()
    assert "xray.png:" in capsys.readouterr().out


def test_predict_main_and_defaults(in_workspace, xray):
    args = predict.parse_args([str(xray)])
    assert args.kind is None and args.checkpoint is None
    assert args.out_dir == Path("docs/figures/predictions/scratch") and args.threshold == 0.5
    predict.main([str(xray), "--threshold", "0.01", *CPU])
    report = json.loads(Path("docs/figures/predictions/scratch/xray_prediction.json").read_text())
    assert report["label"] == "pneumonia" and report["threshold"] == 0.01
    assert "lung-guided" in report["model"]


def test_predict_summary_line_lists_warnings():
    class R:
        regions = ()
        label = Label.NORMAL
        probability = 0.25
        warnings = ("w1", "w2")

    line = predict.summary_line("a.png", R())  # type: ignore[arg-type]
    assert line == "a.png: NORMAL (P(pneumonia)=0.250); regions: none\n  warning: w1\n  warning: w2"


def test_probability_and_positive_int_arguments():
    assert common.probability("0.3") == 0.3 and common.positive_int("4") == 4
    for bad in ("0", "1", "1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            common.probability(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        common.positive_int("0")


def test_serve_builds_the_service_and_starts(in_workspace, monkeypatch):
    args = serve.parse_args(["--port", "9999", "--model", "probe", *CPU])
    assert (args.host, args.port, args.kind, args.threshold) == ("127.0.0.1", 9999, "probe", 0.5)
    assert serve.build(args).model_name.endswith("linear probe (scratch)")
    started = {}
    monkeypatch.setattr(serve, "serve", lambda svc, host, port: started.update(
        model=svc.model_name, host=host, port=port))
    serve.main(["--port", "8123", *CPU])
    assert started == {"model": "lung-guided fine-tuned SimCLR ResNet-18 (scratch)",
                       "host": "127.0.0.1", "port": 8123}


def test_build_atlas_writes_an_atlas(tmp_path, capsys):
    out = build_atlas.run(build_atlas.parse_args(["--out", str(tmp_path / "a.npy")]))
    atlas = np.load(out)
    assert atlas.shape == (64, 64) and atlas[32, 20] > 0.9
    assert f"wrote {out}" in capsys.readouterr().out
    assert build_atlas.default_output().name == "lung_atlas_64.npy"
    assert build_atlas.parse_args([]).out is None


def test_build_atlas_main(tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(build_atlas, "run", lambda args: written.append(args.out))
    build_atlas.main(["--out", str(tmp_path / "b.npy")])
    assert written == [tmp_path / "b.npy"]


# ---- the single entry point ----------------------------------------------------------------


def test_app_dispatches_commands(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(app, "COMMANDS", {name: (lambda argv, n=name: calls.append((n, argv)))
                                          for name in app.COMMANDS})
    assert app.main(["train", "--variant", "library"]) == 0
    assert app.main([]) == 0 and app.main(["--port", "1"]) == 0
    monkeypatch.setattr("sys.argv", ["main.py", "predict", "x.png"])
    assert app.main() == 0
    assert calls == [("train", ["--variant", "library"]), ("serve", []), ("serve", ["--port", "1"]),
                     ("predict", ["x.png"])]
    assert app.main(["--help"]) == 0 and "build-atlas" in capsys.readouterr().out
    assert app.main(["bogus"]) == 2 and "unknown command 'bogus'" in capsys.readouterr().err


def test_app_knows_every_cli():
    assert set(app.COMMANDS) == {"serve", "predict", "train", "finetune", "infer", "compare",
                                 "visualize", "build-atlas"}
