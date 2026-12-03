"""Lung-guided pneumonia classifier: the SimCLR encoder fine-tuned so its evidence stays in the
lungs.

The linear probe separates the classes partly by the heart and mediastinum, which differ
between the normal and pneumonia images of this dataset but are not where pneumonia is. Here the
whole encoder is fine-tuned with an extra loss term: the share of the class-activation map
(evidence for pneumonia over normal) that falls outside the image's lung field. With a ResNet
whose head is global-average-pool + linear, that map is exact and cheap: the head's weight
difference applied to the layer4 feature maps.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet

from .base import BinaryClassifierModule, Stage
from .encoder import FEATURE_DIM, build_encoder, feature_maps, high_resolution
from .losses import outside_lung_penalty

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # image, label, lung mask


class LungGuidedClassifier(BinaryClassifierModule):
    """Fine-tuned encoder (stem max-pool removed for 8x8 evidence maps) + linear head.

    Loss = cross-entropy + `lung_penalty` x share of pneumonia evidence outside the lungs.
    """

    metric_prefix = "classifier"

    def __init__(self, encoder: ResNet | None = None, lung_penalty: float = 1.0,
                 encoder_lr: float = 2e-4, head_lr: float = 2e-3, weight_decay: float = 1e-4,
                 max_epochs: int = 12) -> None:
        super().__init__()
        if lung_penalty < 0:
            raise ValueError(f"lung_penalty must be >= 0, got {lung_penalty}")
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = high_resolution(encoder if encoder is not None else build_encoder())
        for p in self.encoder.parameters():
            p.requires_grad = True
        self.head = nn.Linear(FEATURE_DIM, 2)

    @property
    def cam_layer(self) -> nn.Module:
        layer: nn.Module = self.encoder.layer4
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))  # type: ignore[no-any-return]

    def evidence(self, maps: torch.Tensor) -> torch.Tensor:
        """Class-activation map of pneumonia over normal, B x h x w, clipped at 0."""
        direction = self.head.weight[1] - self.head.weight[0]
        evidence: torch.Tensor = F.relu(torch.einsum("c,bchw->bhw", direction, maps))
        return evidence

    def _step(self, batch: Batch, stage: Stage) -> torch.Tensor:
        x, y, lung_mask = batch
        maps = feature_maps(self.encoder, x)
        logits = self.head(maps.mean(dim=(2, 3)))
        ce = F.cross_entropy(logits, y)
        outside = outside_lung_penalty(self.evidence(maps), lung_mask)
        loss: torch.Tensor = ce + self.hparams["lung_penalty"] * outside
        self._log_metrics(stage, loss, logits, y)
        name = f"{self.metric_prefix}_{stage}"
        self.log(f"{name}/cross_entropy", ce, on_epoch=True, on_step=False)
        self.log(f"{name}/outside_lung", outside, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch: Batch, _: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Batch, _: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: Batch, _: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self) -> Any:
        hp = self.hparams
        opt = torch.optim.AdamW([
            {"params": self.encoder.parameters(), "lr": hp["encoder_lr"]},
            {"params": self.head.parameters(), "lr": hp["head_lr"]},
        ], weight_decay=hp["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["max_epochs"])
        return [opt], [sched]
