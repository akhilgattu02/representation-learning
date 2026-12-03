"""Static configuration: model variants, input size and where artifacts live on disk."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, get_args

Variant: TypeAlias = Literal["scratch", "library"]
VARIANTS: tuple[Variant, ...] = get_args(Variant)

ModelKind: TypeAlias = Literal["classifier", "probe"]
MODEL_KINDS: tuple[ModelKind, ...] = get_args(ModelKind)

INPUT_SIZE = 64  # PneumoniaMNIST resolution the encoders were trained at


def parse_variant(value: str) -> Variant:
    if value not in VARIANTS:
        raise ValueError(f"unknown variant: {value!r}, expected one of {VARIANTS}")
    return value


@dataclass(frozen=True)
class Paths:
    """Artifact locations, relative to the working directory unless given absolute."""

    data_root: Path = Path("data")
    checkpoints: Path = Path("checkpoints")
    logs: Path = Path("logs")

    def checkpoint_dir(self, variant: Variant) -> Path:
        return self.checkpoints / variant

    def log_dir(self, variant: Variant) -> Path:
        return self.logs / variant

    def probe_checkpoint(self, variant: Variant) -> Path:
        return self.checkpoint_dir(variant) / "linear_probe.ckpt"

    def classifier_checkpoint(self, variant: Variant) -> Path:
        return self.checkpoint_dir(variant) / "classifier.ckpt"

    def model_checkpoint(self, variant: Variant, kind: ModelKind) -> Path:
        if kind == "classifier":
            return self.classifier_checkpoint(variant)
        return self.probe_checkpoint(variant)
