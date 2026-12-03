"""simclr-infer: classify N held-out chest X-rays and log per-image predictions + metrics.

  simclr-infer --variant scratch --num-images 10            # -> logs/scratch/inference_metrics.log
  simclr-infer --model probe --log logs/scratch/probe_inference.log

Also logs, over the full test split, the classification metrics and how much of the model's
pneumonia evidence lies inside the lung fields (for pneumonia images).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from ..anatomy import AtlasLungSegmenter
from ..config import Paths
from ..domain import CLASS_NAMES
from ..evaluation import classification_metrics, extract_features, localization_report, sample_indices
from ..explain import GradCAM
from ..inference import load_model, resolve_model
from ..utils import resolve_device, setup_logger, synchronize
from .common import (add_data_root, add_device, add_model_kind, add_variant, eval_dataset,
                     parser, positive_int, raw_test_dataset)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    add_variant(p)
    add_model_kind(p)
    p.add_argument("--checkpoint", type=Path, help="explicit checkpoint (overrides --model)")
    p.add_argument("--num-images", type=positive_int, default=10)
    p.add_argument("--seed", type=int, default=0)
    add_data_root(p)
    add_device(p)
    p.add_argument("--log", type=Path, help="default: logs/<variant>/inference_metrics.log")
    args = p.parse_args(argv)
    args.log = args.log or Path(f"logs/{args.variant}/inference_metrics.log")
    args.device = resolve_device(args.device)
    return args


def run(args: argparse.Namespace) -> dict[str, float]:
    log = setup_logger("simclr_cxr.infer", args.log)
    device: torch.device = args.device
    spec = resolve_model(Paths(data_root=Path(args.data_root)), args.variant, args.kind,
                         args.checkpoint)
    model = load_model(spec, device)
    test_ds = eval_dataset("test", args.variant, args.data_root)
    labels = np.array(test_ds.labels)
    idx = sample_indices(labels, args.num_images, args.seed)

    log.info("=" * 72)
    log.info(f"{spec.description} — chest X-ray inference")
    log.info(f"Timestamp   : {datetime.now().isoformat(timespec='seconds')}")
    log.info(f"Checkpoint  : {spec.checkpoint}")
    log.info(f"Device      : {device}")
    log.info(f"Dataset     : PneumoniaMNIST test split (64x64), {args.num_images} images, "
             f"seed={args.seed}")
    log.info("=" * 72)
    log.info(f"{'#':>2}  {'test_idx':>8}  {'true':<10}{'pred':<10}{'P(pneumonia)':>13}  {'ms':>6}  ok")

    y_true, y_pred, y_prob, latencies = [], [], [], []
    with torch.no_grad():
        # Warm-up so the first timed image doesn't include kernel compilation
        model(test_ds[int(idx[0])][0].unsqueeze(0).to(device))
        for i, j in enumerate(idx, 1):
            x, y = test_ds[int(j)]
            t0 = time.perf_counter()
            prob = model(x.unsqueeze(0).to(device)).softmax(dim=1)[0, 1].item()
            synchronize(device)
            ms = (time.perf_counter() - t0) * 1000
            pred = int(prob >= 0.5)
            y_true.append(y)
            y_pred.append(pred)
            y_prob.append(prob)
            latencies.append(ms)
            log.info(f"{i:>2}  {j:>8}  {CLASS_NAMES[y]:<10}{CLASS_NAMES[pred]:<10}{prob:>13.4f}"
                     f"  {ms:>6.2f}  {'✓' if pred == y else '✗'}")

    m = classification_metrics(y_true, y_pred, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    log.info("-" * 72)
    log.info(f"METRICS ON {args.num_images} IMAGES (positive class = pneumonia)")
    for k, v in m.items():
        log.info(f"  {k:<20}: {v:.4f}")
    log.info(f"  {'mean_latency_ms':<20}: {np.mean(latencies):.2f}")
    log.info("  confusion matrix (rows=true, cols=pred) [normal, pneumonia]:")
    log.info(f"    normal    {cm[0].tolist()}")
    log.info(f"    pneumonia {cm[1].tolist()}")

    # Reference: same model on the full test split, since N images is a very noisy estimate
    _, probs = extract_features(model, test_ds, device)
    full = classification_metrics(labels, (probs >= 0.5).astype(int), probs)
    log.info("-" * 72)
    log.info(f"REFERENCE: FULL TEST SPLIT ({len(labels)} images)")
    for k, v in full.items():
        log.info(f"  {k:<20}: {v:.4f}")

    raw = raw_test_dataset(args.data_root)
    pneumonia = np.flatnonzero(labels == 1)
    loc = localization_report(GradCAM(model), AtlasLungSegmenter.default(),
                              ((test_ds[int(j)][0], np.asarray(raw.raw_image(int(j))))
                               for j in pneumonia), device)
    log.info("-" * 72)
    log.info(f"WHERE THE EVIDENCE IS: {loc.n_images} pneumonia test images")
    log.info(f"  {'mean_in_lungs':<20}: {loc.mean_in_lungs:.4f}")
    log.info(f"  {'median_in_lungs':<20}: {loc.median_in_lungs:.4f}")
    log.info(f"  {'mostly_in_lungs':<20}: {loc.share_mostly_in_lungs:.4f}  "
             "(share of images with >50% of the evidence inside the lung fields)")
    log.info("=" * 72)
    return m


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
