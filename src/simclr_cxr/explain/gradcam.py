"""Grad-CAM for any `PneumoniaModel`."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..domain import FloatMap, Label, PneumoniaModel, Probabilities


class GradCAM:
    """Grad-CAM on `model.cam_layer`, for the logit of `target` *minus* the other class's.

    With two classes the softmax depends only on that difference, so a feature that raises
    both logits equally is not counted as evidence.
    """

    def __init__(self, model: PneumoniaModel) -> None:
        self.model = model

    def explain(self, x: torch.Tensor,
                target: Label = Label.PNEUMONIA) -> tuple[FloatMap, Probabilities]:
        """(evidence map HxW in [0, 1], class probabilities) for a single image 1xCxHxW."""
        if x.dim() != 4 or x.size(0) != 1:
            raise ValueError(f"expected one image of shape 1xCxHxW, got {tuple(x.shape)}")
        activations: dict[str, torch.Tensor] = {}

        def keep(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
            activations["a"] = output

        handle = self.model.cam_layer.register_forward_hook(keep)
        try:
            with torch.enable_grad():
                # Frozen weights would give no graph; an input that requires grad always does
                logits = self.model(x.clone().requires_grad_(True))
                score = logits[0, int(target)] - logits[0, 1 - int(target)]
                (grads,) = torch.autograd.grad(score, activations["a"])
        finally:
            handle.remove()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations["a"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        probs = logits.softmax(dim=1)[0].detach().cpu().numpy().astype(np.float64)
        return cam.detach().cpu().numpy().astype(np.float32), probs
