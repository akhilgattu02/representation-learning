"""simclr-predict: classify chest X-ray image files and highlight regions of interest.

  simclr-predict docs/samples/*.png                  # -> docs/figures/predictions/scratch/
  simclr-predict my_xray.jpg --variant library --out-dir results/

For each image, writes <stem>_prediction.png (input, Grad-CAM with numbered region boxes,
findings panel) and <stem>_prediction.json, and prints a one-line summary. Any size or color
mode is accepted; images are converted to grayscale and resized to the model's 64x64 input.
Regions are only reported for images predicted as pneumonia.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..data import CLASS_NAMES, get_transforms
from ..data.transforms import VARIANTS
from ..evaluation import find_regions
from ..models import LinearProbe
from ..utils import pick_device
from ..visualization import grad_cam, plot_prediction_report

INPUT_SIZE = 64


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("images", nargs="+", type=Path, help="chest X-ray image files (PNG/JPEG/...)")
    p.add_argument("--variant", choices=VARIANTS, default="scratch")
    p.add_argument("--checkpoint", help="default: checkpoints/<variant>/linear_probe.ckpt")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Grad-CAM activation (0-1) above which a region is reported")
    p.add_argument("--out-dir", type=Path, help="default: docs/figures/predictions/<variant>")
    p.add_argument("--device", help="default: mps > cuda > cpu")
    args = p.parse_args(argv)
    args.checkpoint = args.checkpoint or f"checkpoints/{args.variant}/linear_probe.ckpt"
    args.out_dir = args.out_dir or Path("docs/figures/predictions") / args.variant
    args.device = torch.device(args.device) if args.device else pick_device()
    return args


def load_xray(path) -> Image.Image:
    """Grayscale, model-sized version of any image file."""
    img = Image.open(path).convert("L")
    if img.size != (INPUT_SIZE, INPUT_SIZE):
        img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    return img


def predict_image(probe, image, variant, device, threshold=0.5) -> dict:
    """Prediction, class probabilities, Grad-CAM map and regions for one PIL image."""
    eval_tf = get_transforms(variant)[1]
    cam, probs = grad_cam(probe, eval_tf(image).unsqueeze(0).to(device), target=1)
    pred = int(probs.argmax())
    regions = find_regions(cam, threshold) if pred == 1 else []
    return dict(prediction=CLASS_NAMES[pred], probs=probs, cam=cam, regions=regions)


def run(args):
    probe = LinearProbe.load_from_checkpoint(args.checkpoint, map_location=args.device)
    probe = probe.eval().to(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in args.images:
        image = load_xray(path)
        result = predict_image(probe, image, args.variant, args.device, args.threshold)
        stem = Path(path).stem
        report = {
            "image": str(path),
            "model": f"SimCLR ResNet-18 + linear probe ({args.variant})",
            "prediction": result["prediction"],
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, result["probs"])},
            "gradcam_threshold": args.threshold,
            "regions_of_interest": [r.to_dict() for r in result["regions"]],
        }
        plot_prediction_report(np.asarray(image), result["cam"], result["probs"],
                               result["regions"], f"{Path(path).name} — {args.variant} model",
                               args.out_dir / f"{stem}_prediction.png", args.threshold)
        (args.out_dir / f"{stem}_prediction.json").write_text(json.dumps(report, indent=2))
        zones = ", ".join(r.zone for r in result["regions"]) or "none"
        print(f"{Path(path).name}: {result['prediction'].upper()} "
              f"(P(pneumonia)={report['probabilities']['pneumonia']:.3f}); "
              f"regions of interest: {zones}")
        reports.append(report)
    return reports


def main(argv=None):
    run(parse_args(argv))
