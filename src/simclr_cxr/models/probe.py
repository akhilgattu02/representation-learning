"""Linear evaluation: frozen SimCLR encoder + trainable linear classifier."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet

from .base import BinaryClassifierModule, Stage
from .encoder import FEATURE_DIM, build_encoder


class LinearProbe(BinaryClassifierModule):
    """Frozen SimCLR encoder + trainable linear head (standard linear evaluation protocol).

    Measures how good the self-supervised features are. Its Grad-CAM tends to sit on the heart
    and mediastinum, because nothing tells it where the lungs are; `LungGuidedClassifier` is
    the model to use for localization.
    """

    metric_prefix = "probe"

    def __init__(self, encoder: ResNet | None = None, num_classes: int = 2, lr: float = 1e-3,
                 max_epochs: int = 20) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = encoder if encoder is not None else build_encoder()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.head = nn.Linear(FEATURE_DIM, num_classes)

    @property
    def cam_layer(self) -> nn.Module:
        layer: nn.Module = self.encoder.layer3  # 8x8 at 64px; layer4 is a blocky 4x4
        return layer

    def train(self, mode: bool = True) -> LinearProbe:
        super().train(mode)
        self.encoder.eval()  # frozen: keep BatchNorm running stats fixed while the head trains
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # No torch.no_grad(): the weights are frozen anyway, and Grad-CAM needs the graph
        return self.head(self.encoder(x))  # type: ignore[no-any-return]

    def _step(self, batch: tuple[torch.Tensor, torch.Tensor], stage: Stage) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self._log_metrics(stage, loss, logits, y)
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self) -> Any:
        opt = torch.optim.Adam(self.head.parameters(), lr=self.hparams["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams["max_epochs"])
        return [opt], [sched]
