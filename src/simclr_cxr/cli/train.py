"""simclr-train: SimCLR pretraining, a linear probe, then the lung-guided classifier.

  simclr-train --variant scratch   # our SimCLR implementation
  simclr-train --variant library   # the `simclr` package's model, NT_Xent loss and augmentations

Writes checkpoints/<variant>/ (simclr-*.ckpt, linear_probe.ckpt, classifier.ckpt) and
logs/<variant>/{simclr_pretrain,linear_probe,lung_guided_classifier}/.
Use --skip-finetune to stop after the linear probe.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ..config import Variant
from ..training import TrainConfig, finetune, pretrain, train_probe
from ..utils import seed_everything
from .common import (add_data_root, add_output_dirs, add_variant, parser, paths_from_args,
                     positive_int)


def build_parser() -> argparse.ArgumentParser:
    p = parser(__doc__)
    add_variant(p)
    p.add_argument("--pretrain-epochs", type=positive_int, default=50)
    p.add_argument("--probe-epochs", type=positive_int, default=20)
    p.add_argument("--finetune-epochs", type=positive_int, default=12)
    p.add_argument("--lung-penalty", type=float, default=1.0,
                   help="weight of the outside-the-lungs evidence penalty (0 disables it)")
    p.add_argument("--batch-size", type=positive_int, default=256)
    p.add_argument("--finetune-batch-size", type=positive_int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--accelerator", default="auto", help="auto, cpu, mps, gpu, ...")
    add_data_root(p)
    add_output_dirs(p)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-finetune", action="store_true",
                   help="stop after the linear probe")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    variant: Variant = args.variant
    return TrainConfig(variant=variant, pretrain_epochs=args.pretrain_epochs,
                       probe_epochs=args.probe_epochs, finetune_epochs=args.finetune_epochs,
                       lung_penalty=args.lung_penalty, batch_size=args.batch_size,
                       finetune_batch_size=args.finetune_batch_size,
                       num_workers=args.num_workers, accelerator=args.accelerator,
                       seed=args.seed, paths=paths_from_args(args))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    simclr = pretrain(cfg)
    train_probe(cfg, simclr.encoder)
    if not args.skip_finetune:
        seed_everything(cfg.seed)
        finetune(cfg, simclr.encoder)


if __name__ == "__main__":  # pragma: no cover - lets the VS Code debugger run this module
    main()
