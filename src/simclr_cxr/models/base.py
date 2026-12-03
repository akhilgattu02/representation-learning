"""Shared plumbing for the two pneumonia classifiers: metrics, logging and the CAM contract."""

from __future__ import annotations

from abc import abstractmethod
from typing import Literal, TypeAlias, cast

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import Metric
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

Stage: TypeAlias = Literal["train", "val", "test"]


class BinaryClassifierModule(L.LightningModule):
    """Logs `<prefix>_<stage>/{loss,acc,auroc}` for a 2-class (normal, pneumonia) model.

    Subclasses provide `forward` (logits) and `cam_layer`, which together satisfy the
    `domain.PneumoniaModel` protocol used for inference and Grad-CAM.
    """

    metric_prefix = "model"

    def __init__(self) -> None:
        super().__init__()
        # ModuleDict keys can't shadow nn.Module attributes like "train", hence the suffix
        self.acc = nn.ModuleDict({f"{s}_": BinaryAccuracy() for s in ("train", "val", "test")})
        self.auc = nn.ModuleDict({f"{s}_": BinaryAUROC() for s in ("val", "test")})

    @property
    @abstractmethod
    def cam_layer(self) -> nn.Module:
        """The layer whose activations Grad-CAM explains."""

    def _log_metrics(self, stage: Stage, loss: torch.Tensor, logits: torch.Tensor,
                     y: torch.Tensor) -> None:
        prob = logits.softmax(dim=1)[:, 1]
        key, name = f"{stage}_", f"{self.metric_prefix}_{stage}"
        acc = cast(Metric, self.acc[key])
        acc(prob, y)
        self.log(f"{name}/loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{name}/acc", acc, prog_bar=True, on_epoch=True, on_step=False)
        if key in self.auc:
            auc = cast(Metric, self.auc[key])
            auc(prob, y)
            self.log(f"{name}/auroc", auc, on_epoch=True, on_step=False)
