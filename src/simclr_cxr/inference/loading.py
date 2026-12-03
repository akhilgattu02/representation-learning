"""Load trained classifiers from Lightning checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import ModelKind, Paths, Variant
from ..models import BinaryClassifierModule, LinearProbe, LungGuidedClassifier

_CLASSES: dict[ModelKind, type[BinaryClassifierModule]] = {
    "classifier": LungGuidedClassifier,
    "probe": LinearProbe,
}

MODEL_DESCRIPTIONS: dict[ModelKind, str] = {
    "classifier": "lung-guided fine-tuned SimCLR ResNet-18",
    "probe": "SimCLR ResNet-18 + linear probe",
}


@dataclass(frozen=True)
class ModelSpec:
    variant: Variant
    kind: ModelKind
    checkpoint: Path

    @property
    def description(self) -> str:
        return f"{MODEL_DESCRIPTIONS[self.kind]} ({self.variant})"


def resolve_model(paths: Paths, variant: Variant, kind: ModelKind | None = None,
                  checkpoint: Path | None = None) -> ModelSpec:
    """Which checkpoint to use. Without an explicit `kind`, the lung-guided classifier is
    preferred and the linear probe is the fallback."""
    if checkpoint is not None:
        return ModelSpec(variant, kind or "classifier", Path(checkpoint))
    if kind is None:
        kind = "classifier" if paths.classifier_checkpoint(variant).exists() else "probe"
    return ModelSpec(variant, kind, paths.model_checkpoint(variant, kind))


def load_model(spec: ModelSpec, device: torch.device) -> BinaryClassifierModule:
    if not spec.checkpoint.exists():
        raise FileNotFoundError(f"no checkpoint at {spec.checkpoint}; train one with "
                                f"`python main.py train` (or `finetune`) first")
    model = _CLASSES[spec.kind].load_from_checkpoint(spec.checkpoint, map_location=device)
    return model.eval().to(device)
