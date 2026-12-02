"""Linear evaluation: frozen SimCLR encoder + trainable linear classifier."""

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryAUROC, BinaryAccuracy

from .encoder import FEATURE_DIM, build_encoder


class LinearProbe(L.LightningModule):
    """Frozen SimCLR encoder + trainable linear head (standard linear evaluation protocol)."""

    def __init__(self, encoder: nn.Module | None = None, num_classes=2, lr=1e-3, max_epochs=20):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = encoder if encoder is not None else build_encoder()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.head = nn.Linear(FEATURE_DIM, num_classes)
        # ModuleDict keys can't shadow nn.Module attributes like "train", hence the suffix
        self.acc = nn.ModuleDict({f"{s}_": BinaryAccuracy() for s in ("train", "val", "test")})
        self.auc = nn.ModuleDict({f"{s}_": BinaryAUROC() for s in ("val", "test")})

    def forward(self, x):
        self.encoder.eval()
        with torch.no_grad():
            feats = self.encoder(x)
        return self.head(feats)

    def _step(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        prob = logits.softmax(dim=1)[:, 1]
        key = f"{stage}_"
        self.acc[key](prob, y)
        self.log(f"probe_{stage}/loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"probe_{stage}/acc", self.acc[key], prog_bar=True, on_epoch=True, on_step=False)
        if key in self.auc:
            self.auc[key](prob, y)
            self.log(f"probe_{stage}/auroc", self.auc[key], on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def test_step(self, batch, _):
        self._step(batch, "test")

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.head.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.max_epochs)
        return [opt], [sched]
