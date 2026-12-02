# SimCLR on chest X-rays: from-scratch vs. the `simclr` library

Two SimCLR models were trained on the same unlabelled chest X-rays under the same training
budget, then compared on how useful their learned representations are for detecting pneumonia.

- **From scratch** (`src/model.py:SimCLR`): our own NT-Xent loss, projection head, and
  augmentations tuned for grayscale X-rays.
- **`simclr` library** (`src/model.py:LibrarySimCLR`): the model wrapper, `NT_Xent` loss, and
  `TransformsSimCLR` augmentations from [`simclr==1.0.2`](https://github.com/spijkervet/SimCLR),
  with the library's default hyperparameters.

## TL;DR

| | From scratch | `simclr` library | Random-init encoder |
|---|---:|---:|---:|
| **Test AUROC** (linear probe, 624 images) | **0.981** | 0.972 | — |
| **Test accuracy** (linear probe) | **92.0%** | 90.1% | — |
| kNN accuracy on frozen features (k=20) | **92.5%** | 91.5% | 84.8% |
| AUROC with only **1% of labels** (47 images) | 0.942 ± 0.006 | **0.954 ± 0.012** | 0.914 ± 0.010 |
| **10 inference images**: accuracy | 10 / 10 | 10 / 10 | — |
| Val contrastive accuracy after 50 epochs | **84.0%** | 7.3% | — |

1. **Both models learn useful X-ray representations.** Each beats an untrained encoder by
   6.7–7.7 points of kNN accuracy and 0.04–0.05 AUROC. Every image used for pretraining was unlabelled.
2. **From scratch is slightly better with full labels** (+0.009 AUROC, +1.9 points accuracy).
   With 1% of labels the library is slightly ahead, but the error bars overlap.
3. **The library's code is correct; its defaults are what differ.** Its `NT_Xent` gives exactly
   the same loss as ours on identical inputs (checked to 6 decimal places). The gap comes from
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

## Results

### Pretraining dynamics

![Contrastive accuracy per epoch](figures/contrastive_accuracy.png)

*Contrastive accuracy* measures how often each augmented view picks out its partner among the
511 other views in its batch. Unlike the loss, it doesn't depend on temperature, so it's fair
to compare across the two models. The library's run stays below 2% for its first 15 epochs and
ends at 7.3%. Its pretext task is much harder: crops can be as small as 8% of the image, and
there's strong jitter. A higher τ also gives a weaker gradient signal.

**Low contrastive accuracy doesn't mean bad features.** Despite 7% vs. 84% on the pretext
task, the library's encoder is almost as good downstream. The harder task still pushes the
model towards global lung features.

### Linear probe on the full test split (624 images)

![ROC curves](figures/roc_curves.png)

| Metric | From scratch | `simclr` library |
|---|---:|---:|
| Accuracy | **0.9199** | 0.9006 |
| Precision | **0.8899** | 0.8796 |
| Recall / sensitivity | **0.9949** | 0.9744 |
| Specificity | **0.7949** | 0.7778 |
| F1 | **0.9395** | 0.9246 |
| AUROC | **0.9814** | 0.9719 |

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
most on **#309**, a normal X-ray that the from-scratch model scores 0.48, just under the
cutoff, while the library model is confident at 0.05. Per-image logs are in
`logs/scratch/inference_metrics.log` and `logs/library/inference_metrics.log`.

## Takeaways

- **Use the library for convenience, but tune it for the domain.** Its components are correct,
  but its defaults assume ImageNet/CIFAR colour photos. On grayscale X-rays, hue and saturation
  jitter do nothing useful, and 8% crops can remove the lungs entirely.
- **Domain-aware augmentation helps most when labels are plentiful.** The from-scratch model
  leads at 10% and 100% of labels. With very few labels, the two are statistically tied.
- **Judge representations downstream, not on the pretext task.** Contrastive accuracy was 12×
  apart; downstream AUROC differed by under 0.01.

### Next steps

- **Ablation:** library model + loss with our augmentations and τ = 0.2, to separate the
  effect of the augmentations from the effect of the projection head.
- Longer pretraining (SimCLR usually benefits from hundreds of epochs and larger batches).
- Full-resolution data (`size=224`) and an ImageNet-pretrained baseline.

## Reproduce

```bash
source simclr-env/bin/activate
python train.py --variant scratch     # ~20 min on an Apple M4 (MPS)
python train.py --variant library     # ~20 min
python inference.py --variant scratch # -> logs/scratch/inference_metrics.log
python inference.py --variant library # -> logs/library/inference_metrics.log
python compare.py                     # -> logs/comparison.log, docs/results.json, docs/figures/
```

All numbers on this page come from `docs/results.json`, which `compare.py` generates.
Dataset: [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), 64×64, train 4,708 /
val 524 / test 624.
