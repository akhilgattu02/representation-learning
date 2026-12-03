# SimCLR on chest X-rays: from-scratch vs. the `simclr` library

Two SimCLR models were trained on the same unlabelled chest X-rays under the same training
budget, then compared on how useful their learned representations are for detecting pneumonia.

- **From scratch** (`simclr_cxr.models.SimCLR`): our own NT-Xent loss, projection head, and
  augmentations tuned for grayscale X-rays.
- **`simclr` library** (`simclr_cxr.models.LibrarySimCLR`): the model wrapper, `NT_Xent` loss,
  and `TransformsSimCLR` augmentations from
  [`simclr==1.0.2`](https://github.com/spijkervet/SimCLR), with the library's default
  hyperparameters.

## TL;DR

| | From scratch | `simclr` library | Random-init encoder |
|---|---:|---:|---:|
| **Test AUROC** (linear probe, 624 images) | **0.984** | 0.974 | — |
| **Test accuracy** (linear probe) | **92.1%** | 90.9% | — |
| kNN accuracy on frozen features (k=20) | **92.5%** | 91.5% | 84.8% |
| AUROC with only **1% of labels** (47 images) | 0.942 ± 0.006 | **0.954 ± 0.012** | 0.914 ± 0.010 |
| **10 inference images**: accuracy | 10 / 10 | 10 / 10 | — |
| Test contrastive accuracy (pretraining task) | **81.1%** | 8.1% | — |

1. **Both models learn useful X-ray representations.** Each beats an untrained encoder by
   6.7–7.7 points of kNN accuracy and 0.04–0.05 AUROC. Every image used for pretraining was unlabelled.
2. **From scratch is slightly better with full labels** (+0.010 AUROC, +1.3 points accuracy).
   With 1% of labels the library is slightly ahead, but the error bars overlap.
3. **The library's code is correct; its defaults are what differ.** Its `NT_Xent` gives the same
   loss as ours on identical inputs (checked in `test/test_models.py`). The gap comes from
   default settings designed for colour natural images (below).
4. **10 images can't separate these models.** Both get 10/10. Use the 624-image numbers.

## What exactly differs

Both variants share the same ResNet-18 backbone (1-channel 3×3 stem), 50 pretraining epochs,
batch size 256, AdamW at lr 1e-3 with a cosine schedule, and the same 20-epoch linear probe
and seed. Only the parts the library provides differ:

| Component | From scratch | `simclr` library (defaults) |
|---|---|---|
| Projection head | 512 → 512 → **BatchNorm** → ReLU → 128 | 512 → 512 → ReLU → 64, **no BN, no bias** |
| Temperature τ | **0.2** | 0.5 |
| Random crop scale | **0.35–1.0** | 0.08–1.0 |
| Colour jitter | brightness/contrast 0.4 | brightness/contrast/**saturation 0.8, hue 0.2** |
| Other augmentations | flip, ±10° rotation, Gaussian blur | flip, random grayscale |
| Input normalisation | mean 0.5 / std 0.5 | none |
| Loss implementation | `nt_xent_loss` (vectorised) | `NT_Xent` (mask-based); **numerically identical** |

## Training: train / validation / test loss

![Train, validation and test loss for both stages and both variants](figures/loss_curves.png)

Solid lines are training loss and dashed lines are validation loss. The ◆ is the test-split loss
of the checkpoint that was kept: lowest validation loss for pretraining, highest validation
AUROC for the probe.

- **SimCLR pretraining (top).** Train and validation loss track each other closely for both
  variants, so there's no overfitting. Test loss is close to the best validation loss (2.56 vs.
  2.52 from scratch, 5.12 vs. 5.18 library). The two models' NT-Xent values aren't directly comparable because their
  temperatures differ (0.2 vs. 0.5). The library's curve falls slowly, from 6.2 to 5.2, against
  ln 511 ≈ 6.24 at chance.
- **Linear probe (bottom).** The probe converges within about 10 epochs. Test loss (0.22 / 0.26)
  is clearly higher than validation loss (0.13 / 0.15). MedMNIST builds train and validation from
  one source split of the original dataset and the test set from a different one, so the test
  images are harder. That makes the test numbers below the realistic estimate.

| Final / selected loss | From scratch | `simclr` library |
|---|---:|---:|
| Pretraining NT-Xent: train (epoch 50) | 2.56 | 5.26 |
| Pretraining NT-Xent: validation (best) | 2.52 | 5.18 |
| Pretraining NT-Xent: **test** | **2.56** | **5.12** |
| Probe cross-entropy: train (epoch 20) | 0.128 | 0.160 |
| Probe cross-entropy: validation (epoch 20) | 0.127 | 0.152 |
| Probe cross-entropy: **test** | **0.222** | **0.257** |

### Pretraining-task accuracy

![Contrastive accuracy per epoch](figures/contrastive_accuracy.png)

*Contrastive accuracy* measures how often each augmented view picks out its partner among the
511 other views in its batch. Unlike the loss, it doesn't depend on temperature, so it's fair
to compare across the two models. The library run stays below 2% for its first 15 epochs and
ends at 7.3%. Its pretext task is much harder: crops can be as small as 8% of the image, and
there's strong jitter. A higher τ also gives a weaker gradient signal.

**Low contrastive accuracy doesn't mean bad features.** Despite 8% vs. 81% on the test split's
pretext task, the library's encoder is almost as good downstream.

## The model applied to a single image

`simclr-visualize` traces one test X-ray through each model:

- **Input:** the 64×64 image.
- **SimCLR views:** two random augmentations of the kind each model was pretrained on. They show
  why the library's task is harder: its views can be tiny crops or nearly washed out.
- **Grad-CAM:** which regions of the frozen encoder's `layer3` feature map push the linear head
  towards *pneumonia*.
- **Output:** the probe's class probabilities, with the 0.5 decision threshold dashed.

![Walkthrough of pneumonia test image #318](figures/sample_prediction_318.png)

![Walkthrough of normal test image #511](figures/sample_prediction_511.png)

Both models classify both images correctly and with high confidence (≥ 99% on #318). On the
pneumonia case, both attend to the central and lower lung fields. On the normal case, the
from-scratch map peaks over the mediastinum and the diaphragm edge rather than the lungs. That's
a reminder that 8×8 Grad-CAM at 64×64 resolution is coarse, and that a confident prediction
doesn't show *why* the model is right.

## Inference on sample chest X-rays

`python main.py predict` (or `simclr-predict`) runs the **lung-guided classifier** on any chest
X-ray image file (PNG, JPEG, any size or colour mode) and writes an annotated report plus a JSON
file. The lung field is drawn as a dashed outline; areas where the model's evidence for
pneumonia is concentrated *inside* it are outlined, numbered and named by lung zone, using the
radiographic convention that the image's left side is the patient's right.

```bash
python main.py predict docs/samples/*.png                    # -> docs/figures/predictions/scratch/
python main.py predict docs/samples/*.png --variant library  # -> docs/figures/predictions/library/
```

The four samples in [`docs/samples/`](samples/) are held-out PneumoniaMNIST test images
(#318, #506, #511, #309). The models never saw them during training.

![Prediction report for pneumonia sample #318](figures/predictions/scratch/cxr_test_318_prediction.png)

| Sample | Ground truth | From scratch: P(pneumonia) → prediction | Library: P(pneumonia) → prediction | Regions (both models) |
|---|---|---|---|---|
| `cxr_test_318.png` | pneumonia | 0.999 → **pneumonia** ✓ | 1.000 → **pneumonia** ✓ | right + left middle zone |
| `cxr_test_506.png` | pneumonia | 0.999 → **pneumonia** ✓ | 1.000 → **pneumonia** ✓ | right + left middle zone |
| `cxr_test_511.png` | normal | 0.000 → normal ✓ | 0.000 → normal ✓ | none (predicted normal) |
| `cxr_test_309.png` | normal | 0.527 → pneumonia ✗ (borderline) | 0.415 → normal ✓ | — |

**Why the regions changed.** The earlier reports came from the linear probe, and for both
pneumonia samples its single region was the **central mediastinum**, i.e. the heart. That was
not a quirk of two images: over all 390 pneumonia test images, only ~27% of the probe's Grad-CAM
evidence fell inside the lung fields, and for (almost) none of them was it the majority. The
probe is a frozen encoder plus a linear layer; nothing told it where the lungs are, and in this
dataset heart and chest shape differ between the classes, so it used them.

The lung-guided classifier fine-tunes the SimCLR encoder with an extra loss: the share of its
class-activation map outside the image's lung field (from a position-based lung atlas aligned to
the spine). Full test split, 624 images:

| | Scratch probe | Scratch lung-guided | Library probe | Library lung-guided |
|---|---|---|---|---|
| Accuracy | 0.922 | 0.931 | 0.909 | **0.952** |
| Sensitivity | 0.995 | 0.997 | 0.974 | 0.992 |
| Specificity | 0.799 | 0.821 | 0.799 | **0.885** |
| AUROC | 0.984 | 0.982 | 0.974 | **0.987** |
| Pneumonia evidence inside the lungs (mean) | 27% | 95% | 27% | 93% |
| Pneumonia images with most evidence in the lungs | 0% | 100% | 3% | 100% |

Classification is as good or better, and the evidence moves from the heart into the lungs.
The scratch classifier gets the borderline normal #309 wrong (0.53), which the probe had right
(0.47); on the full split it still makes fewer false positives than the probe.

PneumoniaMNIST has no lesion masks, so the outlines are scored for anatomical plausibility,
not against radiologist-drawn lesions. At 64×64 with 8×8 evidence maps they are coarse: they show
where in the lungs the model's evidence is, not segmented consolidation, and they're no
substitute for a radiologist's read.

## Results

### Linear probe on the full test split (624 images)

![ROC curves](figures/roc_curves.png)

| Metric | From scratch | `simclr` library |
|---|---:|---:|
| Accuracy | **0.9215** | 0.9087 |
| Precision | **0.8920** | 0.8899 |
| Recall / sensitivity | **0.9949** | 0.9744 |
| Specificity | 0.7991 | 0.7991 |
| F1 | **0.9406** | 0.9302 |
| AUROC | **0.9838** | 0.9739 |

Both models catch almost every pneumonia case but wrongly flag about 20% of normal X-rays at
the default 0.5 threshold. The ROC curves show that a higher threshold would trade some
sensitivity for much better specificity.

### Label efficiency

![Label efficiency](figures/label_efficiency.png)

This is the core promise of representation learning. A logistic regression is trained on frozen
features using 1%, 10% or 100% of the training labels (mean ± std over 3 stratified subsamples).
With only **47 labelled X-rays**, both SimCLR encoders reach an AUROC of 0.94–0.95. An untrained
encoder reaches 0.93 even with **all 4,708 labels**.

| Labels used | From scratch | `simclr` library | Random-init encoder |
|---|---:|---:|---:|
| 1% (47) | 0.9423 ± 0.0057 | **0.9542 ± 0.0116** | 0.9144 ± 0.0103 |
| 10% (471) | **0.9767 ± 0.0045** | 0.9746 ± 0.0024 | 0.9186 ± 0.0049 |
| 100% (4,708) | **0.9845** | 0.9757 | 0.9318 |

### Embedding structure

![t-SNE of frozen features](figures/tsne.png)

Neither model saw a label during pretraining, yet both separate normal from pneumonia into
mostly distinct regions. The overlap zone in each plot matches the false positives in the
specificity numbers above.

### 10-image inference

![The 10 inference images](figures/inference_samples.png)

The images are a balanced random sample (5 normal, 5 pneumonia, `seed=0`) from the held-out
test split. Both models get all 10 right, so every metric is 1.000. The two models disagree
most on **#309**, a normal X-ray that the from-scratch model scores 0.47, just under the
cutoff, while the library model is confident at 0.07. Per-image logs are written to
`logs/<variant>/inference_metrics.log` by `simclr-infer`.

## Takeaways

- **Use the library for convenience, but tune it for the domain.** Its components are correct,
  but its defaults assume ImageNet/CIFAR colour photos. On grayscale X-rays, hue and saturation
  jitter do nothing useful, and 8% crops can remove the lungs entirely.
- **Domain-aware augmentation helps most when labels are plentiful.** The from-scratch model
  leads at 10% and 100% of labels. With very few labels, the two are statistically tied.
- **Judge representations downstream, not on the pretext task.** Contrastive accuracy was 10×
  apart; downstream AUROC differed by about 0.01.

### Reproducibility

Pretraining is bit-for-bit reproducible with `--seed 42` on Apple MPS. Rerunning reproduced
every epoch's validation loss and the same selected checkpoints. Linear-probe results can
change in the third decimal place if anything consumes random numbers before the probe starts.

### Next steps

- **Ablation:** library model + loss with our augmentations and τ = 0.2, to separate the
  effect of the augmentations from the effect of the projection head.
- Longer pretraining (SimCLR usually benefits from hundreds of epochs and larger batches).
- Full-resolution data (`size=224`) and an ImageNet-pretrained baseline.

## Reproduce

```bash
pip install -e ".[test]"
simclr-train --variant scratch     # ~20 min on an Apple M4 (MPS)
simclr-train --variant library     # ~20 min
simclr-infer --variant scratch     # -> logs/scratch/inference_metrics.log
simclr-infer --variant library     # -> logs/library/inference_metrics.log
simclr-compare                     # -> logs/comparison.log, docs/results.json, docs/figures/
simclr-visualize                   # -> docs/figures/loss_curves.png, sample_prediction_*.png
simclr-predict docs/samples/*.png  # -> docs/figures/predictions/scratch/*_prediction.{png,json}
```

All numbers on this page come from `docs/results.json` and the Lightning CSV logs.
Dataset: [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), 64×64, train 4,708 /
val 524 / test 624.
