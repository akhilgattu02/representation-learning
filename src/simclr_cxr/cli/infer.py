"""simclr-infer: classify N held-out chest X-rays and log per-image predictions + metrics.

  simclr-infer --variant scratch --num-images 10   # -> logs/scratch/inference_metrics.log
"""

import argparse
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from ..data import CLASS_NAMES, XRayDataset, get_transforms
from ..data.transforms import VARIANTS
from ..evaluation import classification_metrics, extract_features, sample_indices
from ..models import LinearProbe
from ..utils import pick_device, setup_logger, synchronize


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="scratch")
    p.add_argument("--checkpoint", help="default: checkpoints/<variant>/linear_probe.ckpt")
    p.add_argument("--num-images", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", help="default: mps > cuda > cpu")
    p.add_argument("--log", help="default: logs/<variant>/inference_metrics.log")
    args = p.parse_args(argv)
    args.checkpoint = args.checkpoint or f"checkpoints/{args.variant}/linear_probe.ckpt"
    args.log = args.log or f"logs/{args.variant}/inference_metrics.log"
    args.device = torch.device(args.device) if args.device else pick_device()
    return args


def run(args):
    log = setup_logger("simclr_cxr.infer", args.log)
    device = args.device
    model = LinearProbe.load_from_checkpoint(args.checkpoint, map_location=device).eval().to(device)
    test_ds = XRayDataset("test", args.data_root, 64, get_transforms(args.variant)[1])
    labels = np.array(test_ds.labels)
    idx = sample_indices(labels, args.num_images, args.seed)

    log.info("=" * 72)
    log.info(f"SimCLR (ResNet-18) + linear probe — chest X-ray inference [{args.variant}]")
    log.info(f"Timestamp   : {datetime.now().isoformat(timespec='seconds')}")
    log.info(f"Checkpoint  : {args.checkpoint}")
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
    log.info("=" * 72)
    return m


def main(argv=None):
    run(parse_args(argv))
