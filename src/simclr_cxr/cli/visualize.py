"""simclr-visualize: training curves and a per-image walkthrough of both models.

  docs/figures/loss_curves.png              train / val / test loss, both stages, both variants
  docs/figures/sample_prediction_<idx>.png  input -> SimCLR views -> Grad-CAM -> probabilities

By default the walkthrough uses the first pneumonia and first normal image of the balanced
10-image inference sample (seed 0); override with --indices.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import XRayDataset, get_transforms
from ..data.transforms import VARIANTS
from ..evaluation import load_run, sample_indices
from ..evaluation.training_logs import STAGES
from ..utils import pick_device, seed_everything
from ..visualization import grad_cam, plot_loss_curves, plot_sample_prediction
from .common import load_probe


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--indices", type=int, nargs="+", help="test-split image indices to explain")
    p.add_argument("--data-root", default="data")
    p.add_argument("--docs-dir", default="docs")
    p.add_argument("--device", help="default: mps > cuda > cpu")
    args = p.parse_args(argv)
    args.device = torch.device(args.device) if args.device else pick_device()
    return args


def default_indices(labels, num_images=10, seed=0):
    """First pneumonia and first normal image of the balanced inference sample."""
    idx = sample_indices(labels, num_images, seed)
    labels = np.asarray(labels)
    return [int(next(j for j in idx if labels[j] == c)) for c in (1, 0)]


def explain(image, variant, probe, device, seed=0):
    """Two SimCLR augmented views, the Grad-CAM map and class probabilities for one image."""
    two_view_tf, eval_tf = get_transforms(variant)
    seed_everything(seed)
    views = tuple(v[0].numpy() for v in two_view_tf(image))
    cam, probs = grad_cam(probe, eval_tf(image).unsqueeze(0).to(device))
    return dict(views=views, cam=cam, probs=probs)


def run(args):
    fig_dir = Path(args.docs_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = {v: {s: load_run("logs", v, s) for s in STAGES} for v in VARIANTS}
    plot_loss_curves(runs, fig_dir / "loss_curves.png")

    raw = XRayDataset("test", args.data_root, 64, lambda im: im)
    indices = args.indices or default_indices(raw.labels)
    probes = {v: load_probe(v, args.device) for v in VARIANTS}
    written = [fig_dir / "loss_curves.png"]
    for j in indices:
        image, label = raw[j]
        per_variant = {v: explain(image, v, probes[v], args.device) for v in VARIANTS}
        out = fig_dir / f"sample_prediction_{j}.png"
        plot_sample_prediction(image, j, label, per_variant, out)
        written.append(out)
    for path in written:
        print(f"wrote {path}")
    return written


def main(argv=None):
    run(parse_args(argv))
