"""simclr-predict: P(pneumonia) for chest X-ray image files, with outlined lung regions.

  simclr-predict docs/samples/*.png                  # -> docs/figures/predictions/scratch/
  simclr-predict my_xray.jpg --model probe --out-dir results/

For each image, writes <stem>_prediction.png (input, evidence with outlined regions inside the
lung field, findings panel) and <stem>_prediction.json, and prints a one-line summary. Any size
or colour mode is accepted; images are converted to grayscale and resized to the model's 64x64
input. Regions are only reported for images classified as pneumonia.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ..inference import DetectionResult, PneumoniaDetectionService, build_service
from ..utils import resolve_device
from ..visualization import plot_prediction_report
from .common import add_device, add_model_kind, add_variant, parser, probability


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    p.add_argument("images", nargs="+", type=Path, help="chest X-ray image files (PNG/JPEG/...)")
    add_variant(p)
    add_model_kind(p)
    p.add_argument("--checkpoint", type=Path, help="explicit checkpoint (overrides --model)")
    p.add_argument("--threshold", type=probability, default=0.5,
                   help="P(pneumonia) at or above which an image is classified as pneumonia")
    p.add_argument("--region-threshold", type=probability, default=0.5,
                   help="evidence level (0-1, relative to the strongest point in the lungs) "
                        "above which an area is outlined")
    p.add_argument("--out-dir", type=Path, help="default: docs/figures/predictions/<variant>")
    add_device(p)
    args = p.parse_args(argv)
    args.out_dir = args.out_dir or Path("docs/figures/predictions") / args.variant
    args.device = resolve_device(args.device)
    return args


def summary_line(name: str, result: DetectionResult) -> str:
    zones = ", ".join(r.zone for r in result.regions) or "none"
    line = (f"{name}: {result.label.display.upper()} (P(pneumonia)={result.probability:.3f}); "
            f"regions: {zones}")
    return line + "".join(f"\n  warning: {w}" for w in result.warnings)


def predict_file(service: PneumoniaDetectionService, path: Path, out_dir: Path,
                 variant: str) -> dict[str, object]:
    result = service.detect(path)
    report = {"image": str(path), **result.to_dict()}
    plot_prediction_report(result, f"{path.name} — {variant} model",
                           out_dir / f"{path.stem}_prediction.png")
    (out_dir / f"{path.stem}_prediction.json").write_text(json.dumps(report, indent=2))
    print(summary_line(path.name, result))
    return report


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    service = build_service(args.variant, args.kind, args.checkpoint, args.device,
                            threshold=args.threshold, region_threshold=args.region_threshold)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return [predict_file(service, Path(path), args.out_dir, args.variant) for path in args.images]


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
