"""Encoder, losses, SimCLR pretraining modules and the two pneumonia classifiers."""

from .base import BinaryClassifierModule
from .classifier import LungGuidedClassifier
from .encoder import FEATURE_DIM, build_encoder, feature_maps, high_resolution
from .losses import nt_xent_loss, outside_lung_penalty
from .probe import LinearProbe
from .simclr import LibrarySimCLR, SimCLR

PRETRAIN_MODELS: dict[str, type[SimCLR]] = {"scratch": SimCLR, "library": LibrarySimCLR}

__all__ = ["BinaryClassifierModule", "LungGuidedClassifier", "FEATURE_DIM", "build_encoder",
           "feature_maps", "high_resolution", "nt_xent_loss", "outside_lung_penalty",
           "LinearProbe", "LibrarySimCLR", "SimCLR", "PRETRAIN_MODELS"]
