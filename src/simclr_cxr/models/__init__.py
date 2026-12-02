"""Encoder, contrastive loss, SimCLR pretraining modules and the linear probe."""

from .encoder import FEATURE_DIM, build_encoder
from .losses import nt_xent_loss
from .probe import LinearProbe
from .simclr import LibrarySimCLR, SimCLR

PRETRAIN_MODELS = {"scratch": SimCLR, "library": LibrarySimCLR}

__all__ = ["FEATURE_DIM", "build_encoder", "nt_xent_loss", "LinearProbe", "LibrarySimCLR",
           "SimCLR", "PRETRAIN_MODELS"]
