# SimCLR representation learning on chest X-rays

Self-supervised contrastive pretraining ([SimCLR](https://arxiv.org/abs/2002.05709)) with
PyTorch Lightning on PneumoniaMNIST chest X-rays (64×64, normal vs. pneumonia). A from-scratch
implementation is compared with the [`simclr`](https://github.com/spijkervet/SimCLR) library,
and both are evaluated with the standard frozen-encoder linear probe.

**Results, figures and analysis: [`docs/README.md`](docs/README.md).**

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
│   │   └── training_logs.py    reads Lightning CSV logs (train/val/test per stage)
│   ├── visualization/
│   │   ├── style.py            shared palette and matplotlib style
│   │   ├── plots.py            loss curves, ROC, t-SNE, label efficiency, inference grid
│   │   ├── gradcam.py          Grad-CAM for the linear-probe classifier
│   │   └── sample.py           single-image walkthrough figure
│   ├── cli/                    console entry points (train, infer, compare, visualize)
│   └── utils.py                device selection, seeding, logging
├── test/                       pytest suite, 100% line + branch coverage enforced
└── docs/
    ├── README.md               comparison write-up
    ├── results.json            all reported numbers (generated)
    └── figures/                all figures (generated)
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
```

Every command takes `--help`. Useful flags: `--num-images`/`--seed` (infer),
`--indices 318 309` (visualize), `--device cpu`, and `--accelerator cpu` (train).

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
