# SimCLR representation learning on chest X-rays

Self-supervised contrastive pretraining ([SimCLR](https://arxiv.org/abs/2002.05709)) with
PyTorch Lightning on PneumoniaMNIST chest X-rays (64×64, normal vs. pneumonia). A from-scratch
implementation is compared with the [`simclr`](https://github.com/spijkervet/SimCLR) library,
and both are evaluated with the standard frozen-encoder linear probe.

**Results, figures and analysis: [`docs/README.md`](docs/README.md).**

![Prediction report for a pneumonia test X-ray](docs/figures/predictions/scratch/cxr_test_318_prediction.png)

![Train / validation / test loss](docs/figures/loss_curves.png)

## Project structure

```
representation-learning/
├── pyproject.toml              package metadata, console scripts, pytest + coverage config
├── requirements.txt            pinned versions used for the reported results
├── src/simclr_cxr/
│   ├── data/
│   │   ├── transforms.py       SimCLR two-view augmentations, eval transforms, per-variant lookup
│   │   └── dataset.py          PneumoniaMNIST dataset + LightningDataModule
│   ├── models/
│   │   ├── encoder.py          ResNet-18 with a 1-channel 3×3 stem
│   │   ├── losses.py           NT-Xent loss + contrastive accuracy
│   │   ├── simclr.py           SimCLR (from scratch) and LibrarySimCLR (simclr package)
│   │   └── probe.py            LinearProbe: frozen encoder + linear head
│   ├── evaluation/
│   │   ├── metrics.py          accuracy / precision / recall / specificity / F1 / AUROC
│   │   ├── representations.py  feature extraction, kNN, label-efficiency study
│   │   ├── localization.py     Grad-CAM map -> named lung-zone regions of interest
│   │   └── training_logs.py    reads Lightning CSV logs (train/val/test per stage)
│   ├── visualization/
│   │   ├── style.py            shared palette and matplotlib style
│   │   ├── plots.py            loss curves, ROC, t-SNE, label efficiency, inference grid
│   │   ├── gradcam.py          Grad-CAM for the linear-probe classifier
│   │   ├── sample.py           single-image walkthrough figure
│   │   └── abnormality.py      prediction report: input, region boxes, findings panel
│   ├── cli/                    console entry points (train, infer, compare, visualize, predict)
│   └── utils.py                device selection, seeding, logging
├── test/                       pytest suite, 100% line + branch coverage enforced
└── docs/
    ├── README.md               comparison write-up
    ├── results.json            all reported numbers (generated)
    ├── samples/                example chest X-rays (held-out test images) for simclr-predict
    └── figures/                all figures (generated); predictions/<variant>/ for simclr-predict
```

Generated at run time and git-ignored: `data/` (dataset download), `checkpoints/<variant>/`,
and `logs/<variant>/` (Lightning CSV logs, training stdout, inference logs).

## Setup

```bash
source simclr-env/bin/activate
pip install -e ".[test]"
```

## Usage

```bash
simclr-train --variant scratch       # 50 SimCLR epochs + 20 probe epochs (~20 min on Apple M4)
simclr-train --variant library       # same budget, simclr package's model/loss/augmentations
simclr-infer --variant scratch       # 10 test images -> logs/scratch/inference_metrics.log
simclr-infer --variant library       # -> logs/library/inference_metrics.log
simclr-compare                       # tables + comparison figures -> docs/
simclr-visualize                     # loss curves + per-image Grad-CAM walkthroughs -> docs/figures/
simclr-predict path/to/xray.png      # prediction + highlighted regions -> docs/figures/predictions/
```

Every command takes `--help`. Useful flags: `--num-images`/`--seed` (infer),
`--indices 318 309` (visualize), `--variant`/`--threshold`/`--out-dir` (predict),
`--device cpu`, and `--accelerator cpu` (train).

`simclr-predict` accepts any chest X-ray image (PNG/JPEG, any size). It writes a report figure
and a JSON file with the prediction, class probabilities and Grad-CAM regions of interest, named
by lung zone. The regions show where the classifier's evidence is concentrated, not segmented
lesions, and the tool is for research use only, not diagnosis.

## Tests

```bash
source simclr-env/bin/activate   # or run simclr-env/bin/pytest directly
pytest
```

Run pytest from the project environment. A system-wide `pytest` uses a different Python
without `lightning`, `medmnist` or `simclr` and fails with `No module named 'simclr_cxr'`.

The suite replaces PneumoniaMNIST with a small synthetic dataset (`test/conftest.py`), so it
runs in about 45 seconds without downloading anything. It trains both variants end to end
through the real CLI and checks every module. `pyproject.toml` fails the run if line or branch
coverage of `src/simclr_cxr` falls below 100%.
