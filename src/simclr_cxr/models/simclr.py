"""SimCLR pretraining LightningModules: our implementation and the `simclr`-package one."""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

import lightning as L
import torch
import torch.nn as nn
from torchvision.models import ResNet

from .encoder import FEATURE_DIM, build_encoder
from .losses import nt_xent_loss

TwoViewBatch: TypeAlias = tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]
PretrainStage: TypeAlias = Literal["pretrain_train", "pretrain_val", "pretrain_test"]


class SimCLR(L.LightningModule):
    def __init__(self, hidden_dim: int = 512, proj_dim: int = 128, temperature: float = 0.2,
                 lr: float = 1e-3, weight_decay: float = 1e-4, max_epochs: int = 50) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.encoder: ResNet = build_encoder()
        self.projector = nn.Sequential(
            nn.Linear(FEATURE_DIM, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)  # type: ignore[no-any-return]

    def _step(self, batch: TwoViewBatch, stage: PretrainStage) -> torch.Tensor:
        (x1, x2), _ = batch
        loss, acc = nt_xent_loss(self.projector(self.encoder(x1)),
                                 self.projector(self.encoder(x2)),
                                 self.hparams["temperature"])
        self._log(stage, loss, acc)
        return loss

    def _log(self, stage: PretrainStage, loss: torch.Tensor, acc: torch.Tensor) -> None:
        self.log(f"{stage}/loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{stage}/contrastive_acc", acc, prog_bar=True, on_epoch=True, on_step=False)

    def training_step(self, batch: TwoViewBatch, _: int) -> torch.Tensor:
        return self._step(batch, "pretrain_train")

    def validation_step(self, batch: TwoViewBatch, _: int) -> None:
        self._step(batch, "pretrain_val")

    def test_step(self, batch: TwoViewBatch, _: int) -> None:
        self._step(batch, "pretrain_test")

    def configure_optimizers(self) -> Any:
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"],
                                weight_decay=self.hparams["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams["max_epochs"])
        return [opt], [sched]


class LibrarySimCLR(SimCLR):
    """SimCLR built from the `simclr` package (Spijkervet/SimCLR): its model wrapper
    (encoder + bias-free MLP projector, no BatchNorm) and its NT_Xent loss, with the
    package's default projection_dim=64 and temperature=0.5. Training loop, optimizer and
    backbone are shared with the from-scratch SimCLR so only the library parts differ."""

    def __init__(self, proj_dim: int = 64, temperature: float = 0.5, lr: float = 1e-3,
                 weight_decay: float = 1e-4, max_epochs: int = 50) -> None:
        L.LightningModule.__init__(self)
        # Explicit dict: Lightning's frame inspection can't see a subclass __init__ that
        # bypasses super().__init__()
        self.save_hyperparameters(dict(proj_dim=proj_dim, temperature=temperature, lr=lr,
                                       weight_decay=weight_decay, max_epochs=max_epochs))
        from simclr import SimCLR as SimCLRNet
        self.model = SimCLRNet(build_encoder(), projection_dim=proj_dim, n_features=FEATURE_DIM)
        self._criteria: dict[int, Any] = {}

    @property
    def encoder(self) -> ResNet:
        encoder: ResNet = self.model.encoder
        return encoder

    def _criterion(self, batch_size: int) -> Any:
        # NT_Xent precomputes a CPU mask for a fixed batch size; cache one per size
        if batch_size not in self._criteria:
            from simclr.modules import NT_Xent
            self._criteria[batch_size] = NT_Xent(batch_size, self.hparams["temperature"],
                                                 world_size=1)
        crit = self._criteria[batch_size]
        crit.mask = crit.mask.to(self.device)
        return crit

    def _step(self, batch: TwoViewBatch, stage: PretrainStage) -> torch.Tensor:
        (x1, x2), _ = batch
        _, _, z1, z2 = self.model(x1, x2)
        loss: torch.Tensor = self._criterion(x1.size(0))(z1, z2)
        _, acc = nt_xent_loss(z1.detach(), z2.detach(), self.hparams["temperature"])
        self._log(stage, loss, acc)
        return loss
