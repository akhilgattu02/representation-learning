"""Argument helpers and loaders shared by the CLIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from ..config import MODEL_KINDS, VARIANTS, INPUT_SIZE, Paths, Variant
from ..data import XRayDataset, get_transforms
from ..inference import ModelSpec, load_model
from ..models import LinearProbe


def parser(doc: str | None) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=doc,
                                   formatter_class=argparse.RawTextHelpFormatter)


def add_variant(p: argparse.ArgumentParser) -> None:
    p.add_argument("--variant", choices=VARIANTS, default="scratch",
                   help="which SimCLR implementation's encoder (default: scratch)")


def add_device(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", help="default: mps > cuda > cpu")


def add_model_kind(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=MODEL_KINDS, dest="kind",
                   help="classifier = lung-guided fine-tuned model, probe = linear probe "
                        "(default: classifier if trained, else probe)")


def add_data_root(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", default="data")


def add_output_dirs(p: argparse.ArgumentParser) -> None:
    p.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"),
                   help="where checkpoints/<variant>/ goes (use another directory for "
                        "experiments, so the served model is not overwritten)")
    p.add_argument("--logs-dir", type=Path, default=Path("logs"))


def paths_from_args(args: argparse.Namespace) -> Paths:
    return Paths(data_root=Path(args.data_root), checkpoints=args.checkpoints_dir,
                 logs=args.logs_dir)


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def probability(value: str) -> float:
    x = float(value)
    if not 0.0 < x < 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1 (exclusive), got {x}")
    return x


def load_probe(variant: Variant, device: torch.device, paths: Paths = Paths()) -> LinearProbe:
    model = load_model(ModelSpec(variant, "probe", paths.probe_checkpoint(variant)), device)
    assert isinstance(model, LinearProbe)
    return model


def eval_dataset(split: str, variant: Variant, data_root: str | Path) -> XRayDataset[torch.Tensor]:
    return XRayDataset(split, str(data_root), INPUT_SIZE, get_transforms(variant)[1])  # type: ignore[arg-type]


def raw_test_dataset(data_root: str | Path) -> XRayDataset[Image.Image]:
    return XRayDataset("test", str(data_root), INPUT_SIZE, lambda image: image)
