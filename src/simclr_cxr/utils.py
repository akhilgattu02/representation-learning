"""Small runtime helpers: device selection, seeding and logging."""

from __future__ import annotations

import logging
from pathlib import Path

import lightning as L
import torch


def pick_device() -> torch.device:
    """Best available accelerator: Apple MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_device(name: str | None) -> torch.device:
    """`name` as a device, or the best available one when it is None or empty."""
    return torch.device(name) if name else pick_device()


def synchronize(device: torch.device) -> None:
    """Block until queued kernels finish so wall-clock timings are honest."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed: int) -> None:
    L.seed_everything(seed, workers=True)


def setup_logger(name: str, path: str | Path) -> logging.Logger:
    """Logger that writes plain lines to both `path` (overwritten) and stderr."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):  # re-entrant: drop handlers from a previous call
        h.close()
        log.removeHandler(h)
    handlers: tuple[logging.Handler, ...] = (logging.FileHandler(path, mode="w"),
                                             logging.StreamHandler())
    for h in handlers:
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    return log
