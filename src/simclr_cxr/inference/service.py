"""The pneumonia detection service: one image in, probability + outlined evidence out.

`PneumoniaDetectionService` only orchestrates. Every step is a collaborator passed in through
the constructor (preprocessor, model, explainer, lung segmenter, region extractor, quality
check), so each can be replaced or tested on its own; `build_service` wires the defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from ..anatomy import AtlasLungSegmenter
from ..config import ModelKind, Paths, Variant
from ..data.transforms import get_transforms
from ..domain import (BoolMask, Explainer, FloatMap, GrayImage, Label, LungSegmenter, Polygon,
                      Probabilities, QualityCheck, Region, RegionExtractor)
from ..explain import GradCAM, LungRegionExtractor, evidence_in_lungs, outline
from .loading import ModelSpec, load_model, resolve_model
from .preprocessing import PreparedImage, XRayPreprocessor
from .quality import default_quality_check

DISCLAIMER = ("Research prototype trained on 64x64 pediatric chest X-rays (PneumoniaMNIST). "
              "Not a medical device and not a diagnosis. Outlines show where the model's "
              "evidence is, not segmented lesions.")


@dataclass(frozen=True)
class DetectionResult:
    probability: float  # P(pneumonia)
    threshold: float  # decision threshold applied to `probability`
    probabilities: Probabilities  # [P(normal), P(pneumonia)]
    regions: tuple[Region, ...]  # empty unless the image is classified as pneumonia
    lung_field: BoolMask  # on the model grid
    evidence: FloatMap  # Grad-CAM for pneumonia on the model grid, in [0, 1]
    evidence_in_lungs: float  # share of the evidence inside the lung field
    warnings: tuple[str, ...]
    model: str
    grid_size: int  # side of the model grid all pixel coordinates refer to
    model_image: GrayImage  # the grayscale grid_size x grid_size image the model saw

    @property
    def label(self) -> Label:
        return Label.PNEUMONIA if self.probability >= self.threshold else Label.NORMAL

    def lung_outline(self) -> tuple[Polygon, ...]:
        return outline(self.lung_field)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe summary. Polygon points are normalized to [0, 1] of image width/height,
        so they can be drawn over the original image at any size."""
        scale = float(self.grid_size)

        def normalize(polygons: tuple[Polygon, ...]) -> list[list[list[float]]]:
            return [[[round(x / scale, 4), round(y / scale, 4)] for x, y in p] for p in polygons]

        return {
            "label": self.label.display,
            "probability_pneumonia": round(self.probability, 4),
            "probabilities": {label.display: round(float(self.probabilities[label]), 4)
                              for label in Label},
            "threshold": self.threshold,
            "evidence_in_lungs": round(self.evidence_in_lungs, 4),
            "regions": [{**r.to_dict(), "contours": normalize(r.contours)}
                        for r in self.regions],
            "lung_field_outline": normalize(self.lung_outline()),
            "warnings": list(self.warnings),
            "model": self.model,
            "grid_size": self.grid_size,
            "disclaimer": DISCLAIMER,
        }


class PneumoniaDetectionService:
    def __init__(self, preprocessor: XRayPreprocessor, explainer: Explainer,
                 segmenter: LungSegmenter, region_extractor: RegionExtractor,
                 quality_check: QualityCheck, device: torch.device, model_name: str,
                 threshold: float = 0.5, min_evidence_in_lungs: float = 0.5) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self.preprocessor, self.explainer = preprocessor, explainer
        self.segmenter, self.region_extractor = segmenter, region_extractor
        self.quality_check, self.device = quality_check, device
        self.model_name, self.threshold = model_name, threshold
        self.min_evidence_in_lungs = min_evidence_in_lungs

    def detect(self, source: bytes | str | Path | Image.Image) -> DetectionResult:
        """Raises `InvalidImageError` when `source` is not a readable image."""
        prepared: PreparedImage = self.preprocessor.prepare(source)
        cam, probs = self.explainer.explain(prepared.tensor.to(self.device), Label.PNEUMONIA)
        lungs = self.segmenter.segment(prepared.pixels)
        in_lungs = evidence_in_lungs(cam, lungs)
        probability = float(probs[Label.PNEUMONIA])
        is_pneumonia = probability >= self.threshold
        regions = tuple(self.region_extractor.extract(cam, lungs)) if is_pneumonia else ()
        warnings = self.quality_check.check(prepared.original)
        if is_pneumonia and in_lungs < self.min_evidence_in_lungs:
            warnings.append(f"Only {in_lungs:.0%} of the model's evidence is inside the lung "
                            "fields; the prediction may rest on something other than the lungs.")
        return DetectionResult(probability=probability, threshold=self.threshold,
                               probabilities=probs, regions=regions, lung_field=lungs,
                               evidence=cam, evidence_in_lungs=in_lungs,
                               warnings=tuple(warnings), model=self.model_name,
                               grid_size=self.preprocessor.size,
                               model_image=prepared.pixels)


def build_service(variant: Variant = "scratch", kind: ModelKind | None = None,
                  checkpoint: Path | None = None, device: torch.device | None = None,
                  paths: Paths = Paths(), threshold: float = 0.5,
                  region_threshold: float = 0.5) -> PneumoniaDetectionService:
    """Composition root: the default collaborators for a trained model on disk."""
    device = device or torch.device("cpu")
    spec: ModelSpec = resolve_model(paths, variant, kind, checkpoint)
    model = load_model(spec, device)
    segmenter = AtlasLungSegmenter.default()
    return PneumoniaDetectionService(
        preprocessor=XRayPreprocessor(get_transforms(variant)[1]),
        explainer=GradCAM(model),
        segmenter=segmenter,
        region_extractor=LungRegionExtractor(threshold=region_threshold),
        quality_check=default_quality_check(segmenter),
        device=device,
        model_name=spec.description,
        threshold=threshold,
    )
