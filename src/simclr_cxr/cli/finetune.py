"""simclr-finetune: train only the lung-guided classifier, starting from the SimCLR encoder
inside an existing linear-probe checkpoint (no need to repeat pretraining).

  simclr-finetune --variant scratch            # -> checkpoints/scratch/classifier.ckpt
  simclr-finetune --lung-penalty 0             # ablation: plain fine-tuning, no lung guidance

Logs to logs/<variant>/lung_guided_classifier/; the test metrics include
classifier_test/outside_lung, the share of pneumonia evidence outside the lung field.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..training import TrainConfig, encoder_from_probe, finetune
from ..utils import seed_everything
from .common import (add_data_root, add_output_dirs, add_variant, parser, paths_from_args,
                     positive_int)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    add_variant(p)
    p.add_argument("--init", type=Path,
                   help="linear-probe checkpoint whose encoder to start from "
                        "(default: checkpoints/<variant>/linear_probe.ckpt)")
    p.add_argument("--epochs", type=positive_int, default=12)
    p.add_argument("--lung-penalty", type=float, default=1.0)
    p.add_argument("--batch-size", type=positive_int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--accelerator", default="auto")
    add_data_root(p)
    add_output_dirs(p)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> Path:
    paths = paths_from_args(args)
    cfg = TrainConfig(variant=args.variant, finetune_epochs=args.epochs,
                      lung_penalty=args.lung_penalty, finetune_batch_size=args.batch_size,
                      num_workers=args.num_workers, accelerator=args.accelerator,
                      seed=args.seed, paths=paths)
    seed_everything(cfg.seed)
    encoder = encoder_from_probe(args.init or paths.probe_checkpoint(cfg.variant))
    return finetune(cfg, encoder)


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
