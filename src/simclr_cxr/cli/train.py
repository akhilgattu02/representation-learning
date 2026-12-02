"""simclr-train: SimCLR self-supervised pretraining, then a linear probe on frozen features.

  simclr-train --variant scratch   # our SimCLR implementation
  simclr-train --variant library   # the `simclr` package's model, NT_Xent loss and augmentations

Writes checkpoints/<variant>/ and logs/<variant>/{simclr_pretrain,linear_probe}/.
"""

import argparse

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from ..data import XRayDataModule
from ..data.transforms import VARIANTS
from ..models import PRETRAIN_MODELS, LinearProbe
from ..utils import seed_everything


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="scratch")
    p.add_argument("--pretrain-epochs", type=int, default=50)
    p.add_argument("--probe-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    ckpt_dir, log_dir = f"checkpoints/{args.variant}", f"logs/{args.variant}"
    trainer_kw = dict(accelerator=args.accelerator, devices=1, log_every_n_steps=5)

    def datamodule(contrastive):
        return XRayDataModule(root=args.data_root, batch_size=args.batch_size,
                              num_workers=args.num_workers, contrastive=contrastive,
                              variant=args.variant)

    # ---- Stage 1: contrastive pretraining (labels unused) ----
    model_cls = PRETRAIN_MODELS[args.variant]
    ckpt = ModelCheckpoint(dirpath=ckpt_dir, filename="simclr-{epoch:02d}",
                           monitor="pretrain_val/loss", mode="min")
    trainer = L.Trainer(max_epochs=args.pretrain_epochs,
                        logger=CSVLogger(log_dir, name="simclr_pretrain"),
                        callbacks=[ckpt, LearningRateMonitor()], **trainer_kw)
    pretrain_dm = datamodule(contrastive=True)
    trainer.fit(model_cls(max_epochs=args.pretrain_epochs), pretrain_dm)
    trainer.test(datamodule=pretrain_dm, ckpt_path=ckpt.best_model_path)
    simclr = model_cls.load_from_checkpoint(ckpt.best_model_path)
    print(f"Best SimCLR checkpoint: {ckpt.best_model_path}")

    # ---- Stage 2: linear evaluation on the frozen encoder ----
    probe_ckpt = ModelCheckpoint(dirpath=ckpt_dir, filename="linear_probe",
                                 monitor="probe_val/auroc", mode="max")
    trainer = L.Trainer(max_epochs=args.probe_epochs,
                        logger=CSVLogger(log_dir, name="linear_probe"),
                        callbacks=[probe_ckpt], **trainer_kw)
    probe_dm = datamodule(contrastive=False)
    trainer.fit(LinearProbe(encoder=simclr.encoder, max_epochs=args.probe_epochs), probe_dm)
    trainer.test(datamodule=probe_dm, ckpt_path=probe_ckpt.best_model_path)
    print(f"Best linear-probe checkpoint: {probe_ckpt.best_model_path}")
