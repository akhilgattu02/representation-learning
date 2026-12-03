"""simclr-visualize: training curves and a per-image walkthrough of both models.

  docs/figures/loss_curves.png              train / val / test loss, both stages, both variants
  docs/figures/sample_prediction_<idx>.png  input -> SimCLR views -> Grad-CAM -> probabilities

By default the walkthrough uses the first pneumonia and first normal image of the balanced
10-image inference sample (seed 0); override with --indices.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from ..config import VARIANTS, Variant
from ..data import get_transforms
from ..evaluation import load_run, sample_indices
from ..explain import GradCAM
from ..models import LinearProbe
from ..utils import resolve_device, seed_everything
from ..visualization import VariantExplanation, plot_loss_curves, plot_sample_prediction
from .common import add_data_root, add_device, load_probe, parser, raw_test_dataset

LOSS_STAGES = ("pretrain", "probe")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    p.add_argument("--indices", type=int, nargs="+", help="test-split image indices to explain")
    add_data_root(p)
    p.add_argument("--docs-dir", default="docs")
    add_device(p)
    args = p.parse_args(argv)
    args.device = resolve_device(args.device)
    return args


def default_indices(labels: npt.ArrayLike, num_images: int = 10, seed: int = 0) -> list[int]:
    """First pneumonia and first normal image of the balanced inference sample."""
    idx = sample_indices(labels, num_images, seed)
    labels = np.asarray(labels)
    return [int(next(j for j in idx if labels[j] == c)) for c in (1, 0)]


def explain(image: Image.Image, variant: Variant, probe: LinearProbe, device: torch.device,
            seed: int = 0) -> VariantExplanation:
    """Two SimCLR augmented views, the Grad-CAM map and class probabilities for one image."""
    two_view_tf, eval_tf = get_transforms(variant)
    seed_everything(seed)
    view1, view2 = two_view_tf(image)
    cam, probs = GradCAM(probe).explain(eval_tf(image).unsqueeze(0).to(device))
    return VariantExplanation(views=(view1[0].numpy(), view2[0].numpy()), cam=cam, probs=probs)


def run(args: argparse.Namespace) -> list[Path]:
    fig_dir = Path(args.docs_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = {v: {s: load_run("logs", v, s) for s in LOSS_STAGES} for v in VARIANTS}
    plot_loss_curves(runs, fig_dir / "loss_curves.png")

    raw = raw_test_dataset(args.data_root)
    indices = args.indices or default_indices(raw.labels)
    probes = {v: load_probe(v, args.device) for v in VARIANTS}
    written = [fig_dir / "loss_curves.png"]
    for j in indices:
        image, label = raw[j]
        per_variant = {v: explain(image, v, probes[v], args.device) for v in VARIANTS}
        out = fig_dir / f"sample_prediction_{j}.png"
        plot_sample_prediction(np.asarray(image), j, label, per_variant, out)
        written.append(out)
    for path in written:
        print(f"wrote {path}")
    return written


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
