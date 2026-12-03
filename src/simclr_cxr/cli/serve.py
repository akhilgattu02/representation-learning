"""simclr-serve: the upload page and JSON API for pneumonia detection.

  simclr-serve                       # http://127.0.0.1:8000, lung-guided classifier if trained
  simclr-serve --model probe --port 8080

Only this machine can reach it unless you pass --host 0.0.0.0.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..inference import PneumoniaDetectionService, build_service
from ..utils import resolve_device
from ..web import serve
from .common import add_device, add_model_kind, add_variant, parser, probability


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    add_variant(p)
    add_model_kind(p)
    p.add_argument("--checkpoint", type=Path, help="explicit checkpoint (overrides --model)")
    p.add_argument("--threshold", type=probability, default=0.5,
                   help="P(pneumonia) at or above which an image is classified as pneumonia")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    add_device(p)
    args = p.parse_args(argv)
    args.device = resolve_device(args.device)
    return args


def build(args: argparse.Namespace) -> PneumoniaDetectionService:
    return build_service(args.variant, args.kind, args.checkpoint, args.device,
                         threshold=args.threshold)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    serve(build(args), args.host, args.port)
