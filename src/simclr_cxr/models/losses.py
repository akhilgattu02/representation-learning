"""Training losses: NT-Xent for SimCLR, and the outside-the-lungs evidence penalty."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor,
                 temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized temperature-scaled cross entropy (SimCLR, Chen et al. 2020).

    Returns (loss, top-1 contrastive accuracy: is each view's positive its nearest neighbour?).
    """
    if z1.shape != z2.shape:
        raise ValueError(f"views must have the same shape, got {z1.shape} and {z2.shape}")
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.size(0)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    # Positive for sample i is i+n (and vice versa)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    loss = F.cross_entropy(sim, targets)
    acc = (sim.argmax(dim=1) == targets).float().mean()
    return loss, acc


def outside_lung_penalty(evidence: torch.Tensor, lung_mask: torch.Tensor,
                         eps: float = 1e-6) -> torch.Tensor:
    """Mean share of each image's positive evidence that lies outside its lung field.

    `evidence` is B x h x w (>= 0), `lung_mask` is B x 1 x H x W in [0, 1]; the mask is
    area-averaged down to h x w, so a cell half covered by lung counts as half lung. In [0, 1]:
    0 when all evidence is inside the lungs. Images without evidence contribute 0.
    """
    if evidence.dim() != 3 or lung_mask.dim() != 4:
        raise ValueError(f"expected evidence BxHxW and mask Bx1xHxW, got {tuple(evidence.shape)} "
                         f"and {tuple(lung_mask.shape)}")
    lung = F.adaptive_avg_pool2d(lung_mask, (evidence.size(-2), evidence.size(-1)))[:, 0]
    outside = (evidence * (1 - lung)).sum(dim=(1, 2))
    return (outside / (evidence.sum(dim=(1, 2)) + eps)).mean()
