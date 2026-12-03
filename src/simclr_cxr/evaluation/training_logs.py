"""Read Lightning CSVLogger output written by `simclr-train`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

STAGES = {"pretrain": "simclr_pretrain", "probe": "linear_probe",
          "classifier": "lung_guided_classifier"}


@dataclass
class RunLog:
    epochs: pd.DataFrame  # one row per epoch, columns like "pretrain_val/loss"
    test: dict[str, float]  # metrics from trainer.test on the selected checkpoint


def load_run(log_root: str | Path, variant: str, stage: str) -> RunLog:
    """Latest version of logs/<variant>/<simclr_pretrain|linear_probe>/version_*/metrics.csv."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {tuple(STAGES)}")
    run_dir = Path(log_root) / variant / STAGES[stage]
    versions = list(run_dir.glob("version_*"))
    if not versions:
        raise FileNotFoundError(f"no training logs under {run_dir}")
    version = max(versions, key=lambda p: int(p.name.split("_")[1]))
    df = pd.read_csv(version / "metrics.csv")
    test_cols = [c for c in df.columns if "_test/" in c]
    test = {c: float(df[c].dropna().iloc[-1]) for c in test_cols if df[c].notna().any()}
    fit = df.drop(columns=test_cols).dropna(subset=["epoch"])
    epochs = fit.groupby("epoch").max(numeric_only=True).drop(columns=["step"], errors="ignore")
    epochs = epochs.dropna(how="all")
    epochs.index = epochs.index.astype(int)
    return RunLog(epochs=epochs, test=test)
