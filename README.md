# SimCLR representation learning on chest X-rays

Self-supervised contrastive pretraining ([SimCLR](https://arxiv.org/abs/2002.05709)) with
PyTorch Lightning on PneumoniaMNIST chest X-rays (64×64, normal vs. pneumonia). A from-scratch
implementation is compared with the [`simclr`](https://github.com/spijkervet/SimCLR) library.
On top of the pretrained encoders, a **lung-guided classifier** estimates the probability of
pneumonia and outlines where in the lungs its evidence is, and a small **web UI** serves it:
upload one chest X-ray, get P(pneumonia) and the outlined regions.

![The upload UI on a chest X-ray from a web image search](docs/figures/web_ui.png)

*The upload UI (`python main.py`) on a chest X-ray found through a web image search: P(pneumonia)
87.6%, two outlined regions in the middle zones of both lungs, 88% of the model's evidence inside
the lung fields. This adult X-ray is unlike the 64×64 pediatric training images, so treat it as a
demonstration, not a diagnosis.*

**Full comparison write-up, figures and analysis: [`docs/README.md`](docs/README.md).**

## Results

Full PneumoniaMNIST test split (624 images: 234 normal, 390 pneumonia), decision threshold 0.5,
positive class = pneumonia. *Probe* = frozen SimCLR encoder + linear head; *lung-guided* =
encoder fine-tuned with the outside-the-lungs penalty (the model the UI serves).

| Metric | Scratch probe | Scratch lung-guided | Library probe | Library lung-guided |
|---|---|---|---|---|
| Accuracy | 0.922 | 0.931 | 0.909 | **0.952** |
| Precision | 0.892 | 0.903 | 0.890 | **0.935** |
| Sensitivity (recall) | 0.995 | **0.997** | 0.974 | 0.992 |
| Specificity | 0.799 | 0.821 | 0.799 | **0.885** |
| F1 | 0.941 | 0.948 | 0.930 | **0.963** |
| AUROC | 0.984 | 0.982 | 0.974 | **0.987** |
| Pneumonia evidence inside the lung fields (mean) | 27% | **95%** | 27% | 93% |
| Pneumonia images with most evidence in the lungs | 0% | **100%** | 3% | **100%** |

The last two rows are Grad-CAM localization on the 390 pneumonia images, measured against the
lung field. The probes classify well but look mostly at the heart and mediastinum; the
lung-guided classifiers keep their evidence in the lungs at equal or better accuracy.
PneumoniaMNIST has no lesion masks, so outlines are scored for anatomical plausibility, not
against radiologist-drawn lesions. Reproduce with `python main.py infer --variant <v> --model
<probe|classifier>` (logs in `logs/<variant>/`).

Code quality: 163 tests, 100% line and branch coverage (enforced), `mypy` clean on 50 source
files.

## Architecture

![Architecture: users, entry points, application, components and core layers](docs/figures/architecture.png)

Read it top to bottom; each arrow means "calls". There are two ways in: the browser talks to
the Flask app in `web/`, and the terminal goes through `main.py` → `app.py` → a `cli/` command.
Both ways end up at the application layer, which uses the components below it. Everything can
use the core.

**How a prediction flows:** the page posts the image bytes to `POST /api/predict` →
`PneumoniaDetectionService.detect` ① preprocesses them to a 64×64 tensor → ② `GradCAM` runs the
loaded model (`LungGuidedClassifier` by default) for P(pneumonia) and its evidence map →
③ `AtlasLungSegmenter` finds the lung field → ④ `LungRegionExtractor` outlines the strongest
evidence inside it → ⑤ the quality checks add warnings for inputs unlike the training data →
the server returns JSON plus a heatmap PNG, and the page draws the outlines over the original
image. `POST /api/predict` also takes a form upload:
`curl -F image=@xray.png localhost:8000/api/predict`.

**How training flows:** `training.py` ① pretrains the encoder with SimCLR on unlabeled images,
② trains a linear probe on the frozen encoder, then ③ fine-tunes the lung-guided classifier,
using lung masks from `anatomy/` to penalise evidence outside the lungs. The diagram is drawn
by [docs/scripts/architecture_diagram.py](docs/scripts/architecture_diagram.py).

**Design.** Each step is a separate component behind an interface in `domain.py`, and the service
receives its collaborators through its constructor; `inference.build_service` is the one place
the defaults are wired together. A different model, explainer, lung segmenter, region rule or
quality check can be swapped in without touching the service or the web layer.

## Neural network

All four models share one backbone: **ResNet-18** (torchvision, random init, no ImageNet
weights) adapted to 64×64 single-channel X-rays by replacing the 7×7 stride-2 RGB stem with a
**3×3 stride-1, 1-channel convolution** and removing the final fully connected layer, so it
outputs a 512-d feature vector.

```mermaid
flowchart LR
    X["X-ray<br/>1×64×64"] --> ENC["ResNet-18 encoder<br/>3×3 stem · 4 residual stages<br/>global avg pool → 512-d"]
    ENC -->|"stage 1: SimCLR pretraining"| PROJ["projection MLP<br/>512 → 512 → 128<br/>(library: 512 → 512 → 64)"]
    PROJ --> LOSS["NT-Xent loss<br/>2 augmented views per image"]
    ENC -->|"stage 2: frozen encoder"| HP["linear head<br/>512 → 2"]
    HP --> PROBE["LinearProbe<br/>P(normal), P(pneumonia)"]
    ENC -->|"stage 3: fine-tuned, stem max-pool removed"| HC["linear head<br/>512 → 2"]
    HC --> CLS["LungGuidedClassifier<br/>cross-entropy + λ · evidence outside the lungs"]
```

![Neural network: the ResNet-18 encoder layer by layer, then the three training stages](docs/figures/network.png)

**Panel A** follows one X-ray through the encoder. Each block's height is its feature-map size
and its width is its channel count, so the map shrinks from 64×64 to 8×8 while the channels
grow from 64 to 512. The bold shapes are the lung-guided classifier's; the grey ones in
brackets are SimCLR's and the probe's, which keep the stem max-pool and so have maps half as
wide.

**Panel B** shows the three stages, each starting from the previous stage's encoder:

1. **SimCLR** learns features without labels by matching two augmented views of each image.
   The `simclr`-library variant uses a 512→512→64 projector without BatchNorm and τ = 0.5.
2. **The linear probe** freezes that encoder and trains only a 512→2 layer on top. It is a
   quick test of how good the features are.
3. **The lung-guided classifier** fine-tunes the whole encoder. Its loss has two parts: the
   usual cross-entropy, plus the share of the pneumonia evidence that falls outside the lung
   mask. The evidence map comes from the same weights as the prediction (the head's weight
   difference applied to each 8×8 cell of layer4), so the penalty pushes the model to decide
   from the lungs, not from the heart.

The diagram is drawn by [docs/scripts/network_diagram.py](docs/scripts/network_diagram.py).

### Layer shapes at 64×64 input

| Layer | Linear probe encoder | Lung-guided encoder (no max-pool) | Parameters |
|---|---|---|---|
| `conv1` 3×3, stride 1, 1→64 + BN + ReLU | 64×64×64 | 64×64×64 | 704 |
| `maxpool` 3×3, stride 2 | 64×32×32 | *removed* → 64×64×64 | 0 |
| `layer1` 2 BasicBlocks, 64 ch | 64×32×32 | 64×64×64 | 147,968 |
| `layer2` 2 BasicBlocks, 128 ch, stride 2 | 128×16×16 | 128×32×32 | 525,568 |
| `layer3` 2 BasicBlocks, 256 ch, stride 2 | 256×8×8 | 256×16×16 | 2,099,712 |
| `layer4` 2 BasicBlocks, 512 ch, stride 2 | 512×4×4 | 512×8×8 | 8,393,728 |
| global average pool | 512 | 512 | 0 |
| **encoder total** | | | **11,167,680** |

Each BasicBlock is two 3×3 conv + BatchNorm layers with a residual connection (a 1×1
projection shortcut where the shape changes). Removing the max-pool keeps the same weights but
doubles every feature map, so the classifier's evidence map is 8×8 instead of 4×4: fine enough
to tell the heart from the lung beside it. Grad-CAM reads `layer3` (8×8) for the probe and
`layer4` (8×8) for the lung-guided classifier.

### Heads and parameter counts

| Model | Head | Total parameters | Trained parameters |
|---|---|---|---|
| SimCLR (from scratch) | Linear 512→512 + BatchNorm + ReLU + Linear 512→128 (329,344) | 11,497,024 | all |
| SimCLR (`simclr` library) | Linear 512→512 + ReLU + Linear 512→64, no bias (294,912) | 11,462,592 | all |
| Linear probe | Linear 512→2 (1,026) | 11,168,706 | 1,026 (encoder frozen) |
| Lung-guided classifier | Linear 512→2 (1,026) | 11,168,706 | 11,168,706 (all) |

The projection heads are discarded after pretraining; only the encoder is carried forward.

### Training setup

| | SimCLR pretraining | Linear probe | Lung-guided classifier |
|---|---|---|---|
| Data | train 4,708 · val 524 · test 624 (labels unused) | same splits, labels | same splits, labels + lung masks |
| Loss | NT-Xent, temperature 0.2 (library 0.5) | cross-entropy | cross-entropy + 1.0 × share of evidence outside the lung field |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | Adam, lr 1e-3 (head only) | AdamW, lr 2e-4 encoder / 2e-3 head, weight decay 1e-4 |
| Schedule | cosine, 50 epochs | cosine, 20 epochs | cosine, 12 epochs |
| Batch size | 256 | 256 | 128 |
| Augmentation | two views: random resized crop (0.35–1), flip, ±10° rotation, brightness/contrast jitter, Gaussian blur (library: `TransformsSimCLR` defaults) | none | same flip + small affine (±7°, ±5% shift, 0.95–1.05 scale) applied to image *and* lung mask |
| Checkpoint kept | lowest validation loss | highest validation AUROC | highest validation AUROC |

The class balance is 1,214 normal / 3,494 pneumonia in train and 234 / 390 in test. The lung
field used by the penalty is the packaged atlas (`P(lung) ≥ 0.2`), shifted to each image's
spine. All defaults are overridable from the command line (`python main.py train --help`).

### Hardware

Every experiment ran on an Apple-silicon Mac's GPU through **MPS** (Metal Performance Shaders):

- **Training** (all three stages, both variants): Lightning's `accelerator="auto"` picks MPS,
  and each training log starts with `GPU available: True (mps), used: True`.
- **Inference and evaluation** (`infer`, `compare`, `visualize`, `predict`, `serve`): the device
  defaults to MPS, then CUDA, then CPU (`utils.pick_device`). Each inference log records it in
  its `Device :` line; the results above were produced with `--device mps`.

To use other hardware, pass `--device cpu|cuda` for inference or `--accelerator cpu|gpu` for
training.

## Project structure

```
representation-learning/
├── main.py                     single entry point: `python main.py [command]` (default: serve)
├── pyproject.toml              package metadata, console scripts, pytest/coverage/mypy config
├── requirements.txt            pinned versions used for the reported results
├── .vscode/launch.json         debug configs (web UI; tiny training runs -> checkpoints/debug)
├── src/simclr_cxr/
│   ├── domain.py               shared types (Label, Region) and the component interfaces
│   ├── config.py               variants, model kinds, input size, artifact paths
│   ├── app.py                  command dispatcher behind main.py
│   ├── training.py             the three training stages as functions
│   ├── anatomy/
│   │   └── lung_field.py       lung-field atlas (built from normal images) + spine alignment
│   ├── data/
│   │   ├── transforms.py       SimCLR views, eval transforms, joint image+mask augmentation
│   │   └── dataset.py          PneumoniaMNIST datasets (incl. lung masks) + LightningDataModule
│   ├── models/
│   │   ├── encoder.py          ResNet-18 with a 1-channel 3×3 stem; high-resolution variant
│   │   ├── losses.py           NT-Xent; outside-the-lungs evidence penalty
│   │   ├── simclr.py           SimCLR (from scratch) and LibrarySimCLR (simclr package)
│   │   ├── base.py             shared metrics/logging for the two classifiers
│   │   ├── probe.py            LinearProbe: frozen encoder + linear head
│   │   └── classifier.py       LungGuidedClassifier: fine-tuned, evidence kept in the lungs
│   ├── explain/
│   │   ├── gradcam.py          Grad-CAM for any model exposing `cam_layer`
│   │   └── regions.py          evidence -> outlined, named regions inside the lung field
│   ├── inference/
│   │   ├── preprocessing.py    decode (bytes/path/PIL, EXIF), grayscale, resize, normalize
│   │   ├── quality.py          warnings for colour, collages, aspect, resolution, lung contrast
│   │   ├── loading.py          which checkpoint to load, and loading it
│   │   ├── service.py          PneumoniaDetectionService + build_service (composition root)
│   │   └── rendering.py        transparent heatmap PNG for the web overlay
│   ├── web/
│   │   ├── server.py           Flask app factory: upload page + JSON API
│   │   └── static/index.html   the upload UI
│   ├── evaluation/             metrics, representation probes, evidence localization, logs
│   ├── visualization/          docs figures and the per-image prediction report
│   ├── cli/                    one module per command (train, finetune, serve, predict, ...)
│   └── utils.py                device selection, seeding, logging
├── test/                       pytest suite, 100% line + branch coverage enforced
└── docs/
    ├── README.md               comparison write-up
    ├── results.json            all reported numbers (generated)
    ├── samples/                example chest X-rays (held-out test images)
    └── figures/                all figures; web_ui.png, predictions/<variant>/ for predict
```

Components depend on the interfaces in `domain.py` (`PneumoniaModel`, `Explainer`,
`LungSegmenter`, `RegionExtractor`, `QualityCheck`) and receive their collaborators through
their constructors; `inference.build_service` is the one place the defaults are wired together.

Generated at run time and git-ignored: `data/` (dataset download), `checkpoints/<variant>/`,
and `logs/<variant>/` (Lightning CSV logs, training stdout, inference logs).

## Setup

```bash
source simclr-env/bin/activate
pip install -e ".[test]"
```

## Usage

```bash
python main.py                       # upload UI at http://127.0.0.1:8000
python main.py train                 # SimCLR -> linear probe -> lung-guided classifier
python main.py finetune              # only the lung-guided classifier, from an existing probe
python main.py predict path/to/xray.png   # PNG + JSON report -> docs/figures/predictions/
python main.py infer                 # test metrics + where the evidence is -> logs/<variant>/
python main.py compare               # scratch vs. library tables + figures -> docs/
python main.py visualize             # loss curves + Grad-CAM walkthroughs -> docs/figures/
python main.py --help                # every command; `python main.py <command> --help` for options
```

The same commands are installed as `simclr-serve`, `simclr-train`, `simclr-finetune`,
`simclr-predict`, `simclr-infer`, `simclr-compare`, `simclr-visualize` and
`simclr-build-atlas`. Useful flags: `--variant library`, `--model probe|classifier`,
`--threshold 0.3` (decision threshold), `--device cpu`, `--accelerator cpu` (training).

### Why a second classifier: the heart problem

The linear probe separates normal from pneumonia well, but its Grad-CAM evidence sits on the
heart and mediastinum: nothing in its training says where the lungs are, and in this dataset
heart and chest shape happen to differ between the classes. `LungGuidedClassifier` fine-tunes
the SimCLR encoder (without the stem max-pool, so evidence maps are 8×8 instead of 4×4) with an
extra loss term: the share of its class-activation map that falls outside the image's lung
field. The lung field comes from an atlas of where lungs are on normal X-rays, aligned to each
image's spine; it is position-based on purpose, because pneumonia makes lungs *brighter* and an
intensity rule would cut out exactly the consolidation. See the results table above.

### The upload UI

`python main.py` serves a page where you drop in one chest X-ray and get P(pneumonia), the
outlined regions, the evidence heatmap and the lung field. Inputs unlike the training data get
warnings instead of a silently confident number: colour images, collages of several X-rays
(e.g. figures from image search), very elongated images, tiny images, and images whose lung
fields are not darker than the mediastinum (inverted or non-chest images). The model was trained
on 64×64 pediatric X-rays; it is a research prototype, not a diagnostic tool.

## Tests

```bash
source simclr-env/bin/activate   # or run simclr-env/bin/pytest directly
pytest
```

Run pytest from the project environment. A system-wide `pytest` uses a different Python
without `lightning`, `medmnist` or `simclr` and fails with `No module named 'simclr_cxr'`.

The suite replaces PneumoniaMNIST with a small synthetic dataset (`test/conftest.py`), so it
runs in about a minute without downloading anything. It trains both variants end to end
through the real CLI, serves the web API on a free port, and checks every module.
`pyproject.toml` fails the run if line or branch coverage of `src/simclr_cxr` falls below
100%. Type-check with `python -m mypy`.
