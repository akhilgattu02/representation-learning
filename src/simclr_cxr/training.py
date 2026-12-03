"""The three training stages, as functions the CLIs compose.

1. `pretrain`     SimCLR on unlabeled images (contrastive)
2. `train_probe`  linear probe on the frozen encoder: measures representation quality
3. `finetune`     lung-guided classifier: the encoder fine-tuned with labels, penalised for
                  pneumonia evidence outside the lung field. This is the model the detection
                  service uses.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torchvision.models import ResNet

from .anatomy import AtlasLungSegmenter
from .config import Paths, Variant
from .data import DataMode, XRayDataModule
from .domain import LungSegmenter
from .models import PRETRAIN_MODELS, LinearProbe, LungGuidedClassifier, SimCLR


@dataclass(frozen=True)
class TrainConfig:
    variant: Variant = "scratch"
    pretrain_epochs: int = 50
    probe_epochs: int = 20
    finetune_epochs: int = 12
    lung_penalty: float = 1.0
    batch_size: int = 256
    finetune_batch_size: int = 128
    num_workers: int = 0
    accelerator: str = "auto"
    seed: int = 42
    paths: Paths = field(default_factory=Paths)

    def __post_init__(self) -> None:
        for name in ("pretrain_epochs", "probe_epochs", "finetune_epochs", "batch_size",
                     "finetune_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if self.lung_penalty < 0:
            raise ValueError(f"lung_penalty must be >= 0, got {self.lung_penalty}")


def _datamodule(cfg: TrainConfig, mode: DataMode, batch_size: int,
                segmenter: LungSegmenter | None = None) -> XRayDataModule:
    return XRayDataModule(root=str(cfg.paths.data_root), batch_size=batch_size,
                          num_workers=cfg.num_workers, mode=mode, variant=cfg.variant,
                          segmenter=segmenter)


def _trainer(cfg: TrainConfig, epochs: int, log_name: str,
             callbacks: list[L.Callback]) -> L.Trainer:
    return L.Trainer(max_epochs=epochs, accelerator=cfg.accelerator, devices=1,
                     log_every_n_steps=5, callbacks=callbacks,
                     logger=CSVLogger(cfg.paths.log_dir(cfg.variant), name=log_name))


def pretrain(cfg: TrainConfig) -> SimCLR:
    """Contrastive pretraining (labels unused); returns the best-validation-loss model."""
    ckpt = ModelCheckpoint(dirpath=cfg.paths.checkpoint_dir(cfg.variant),
                           filename="simclr-{epoch:02d}", monitor="pretrain_val/loss", mode="min")
    trainer = _trainer(cfg, cfg.pretrain_epochs, "simclr_pretrain", [ckpt, LearningRateMonitor()])
    datamodule = _datamodule(cfg, "contrastive", cfg.batch_size)
    model_cls = PRETRAIN_MODELS[cfg.variant]
    trainer.fit(model_cls(max_epochs=cfg.pretrain_epochs), datamodule)
    trainer.test(datamodule=datamodule, ckpt_path=ckpt.best_model_path)
    print(f"Best SimCLR checkpoint: {ckpt.best_model_path}")
    return model_cls.load_from_checkpoint(ckpt.best_model_path, map_location="cpu")


def train_probe(cfg: TrainConfig, encoder: ResNet) -> Path:
    """Linear evaluation on the frozen encoder; returns the best-validation-AUROC checkpoint."""
    ckpt = ModelCheckpoint(dirpath=cfg.paths.checkpoint_dir(cfg.variant), filename="linear_probe",
                           monitor="probe_val/auroc", mode="max")
    trainer = _trainer(cfg, cfg.probe_epochs, "linear_probe", [ckpt])
    datamodule = _datamodule(cfg, "eval", cfg.batch_size)
    trainer.fit(LinearProbe(encoder=encoder, max_epochs=cfg.probe_epochs), datamodule)
    trainer.test(datamodule=datamodule, ckpt_path=ckpt.best_model_path)
    print(f"Best linear-probe checkpoint: {ckpt.best_model_path}")
    return Path(ckpt.best_model_path)


def finetune(cfg: TrainConfig, encoder: ResNet, segmenter: LungSegmenter | None = None) -> Path:
    """Lung-guided fine-tuning. The best-validation-AUROC epoch is copied to
    `paths.classifier_checkpoint(variant)`, which the detection service loads."""
    segmenter = segmenter or AtlasLungSegmenter.default()
    ckpt = ModelCheckpoint(dirpath=cfg.paths.checkpoint_dir(cfg.variant),
                           filename="classifier-{epoch:02d}", monitor="classifier_val/auroc",
                           mode="max")
    trainer = _trainer(cfg, cfg.finetune_epochs, "lung_guided_classifier", [ckpt])
    datamodule = _datamodule(cfg, "lung", cfg.finetune_batch_size, segmenter)
    model = LungGuidedClassifier(encoder=encoder, lung_penalty=cfg.lung_penalty,
                                 max_epochs=cfg.finetune_epochs)
    trainer.fit(model, datamodule)
    trainer.test(datamodule=datamodule, ckpt_path=ckpt.best_model_path)
    target = cfg.paths.classifier_checkpoint(cfg.variant)
    shutil.copyfile(ckpt.best_model_path, target)
    print(f"Lung-guided classifier: {target} (from {Path(ckpt.best_model_path).name})")
    return target


def encoder_from_probe(checkpoint: Path) -> ResNet:
    """The SimCLR encoder stored inside a linear-probe checkpoint (it is the best pretrained
    encoder, frozen), so fine-tuning can start without repeating pretraining."""
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"no linear-probe checkpoint at {checkpoint}")
    return LinearProbe.load_from_checkpoint(checkpoint, map_location="cpu").encoder
