"""How much of a model's pneumonia evidence falls inside the lungs, over a set of images.

PneumoniaMNIST has no lesion masks, so lesion-level localization cannot be scored. What can be
scored is whether the evidence is anatomically plausible: inside the lung fields rather than on
the heart, mediastinum or image edges.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..domain import Explainer, GrayImage, Label, LungSegmenter
from ..explain import evidence_in_lungs


@dataclass(frozen=True)
class EvidenceLocalization:
    n_images: int
    mean_in_lungs: float  # mean share of evidence inside the lung field
    median_in_lungs: float
    share_mostly_in_lungs: float  # fraction of images with more than half the evidence inside

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def localization_report(explainer: Explainer, segmenter: LungSegmenter,
                        samples: Iterable[tuple[torch.Tensor, GrayImage]],
                        device: torch.device) -> EvidenceLocalization:
    """`samples` yields (model input CxHxW, raw grayscale image HxW) pairs."""
    shares = []
    for x, raw in samples:
        cam, _ = explainer.explain(x.unsqueeze(0).to(device), Label.PNEUMONIA)
        shares.append(evidence_in_lungs(cam, segmenter.segment(raw)))
    if not shares:
        raise ValueError("no samples to evaluate")
    values = np.asarray(shares)
    return EvidenceLocalization(n_images=len(values), mean_in_lungs=float(values.mean()),
                                median_in_lungs=float(np.median(values)),
                                share_mostly_in_lungs=float((values > 0.5).mean()))
