"""Grad-CAM for the linear-probe classifier."""

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(probe, x: torch.Tensor, target: int = 1, layer: str = "layer3"):
    """Grad-CAM heatmap for class `target` on a single image.

    Uses ResNet `layer3` (8x8 maps for 64x64 inputs) rather than `layer4` (4x4) for a less
    blocky map. Returns (heatmap HxW in [0, 1], class probabilities).
    """
    probe.eval()
    acts = {}
    handle = getattr(probe.encoder, layer).register_forward_hook(
        lambda _m, _i, out: acts.__setitem__("a", out))
    try:
        with torch.enable_grad():
            # Encoder weights are frozen, so gradients flow only because the input requires grad
            x = x.clone().requires_grad_(True)
            logits = probe.head(probe.encoder(x))
            (grads,) = torch.autograd.grad(logits[0, target], acts["a"])
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts["a"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), logits.softmax(dim=1)[0].detach().cpu().numpy()
