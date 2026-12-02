"""NT-Xent contrastive loss."""

import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float):
    """Normalized temperature-scaled cross entropy (SimCLR, Chen et al. 2020).

    Returns (loss, top-1 contrastive accuracy: is each view's positive its nearest neighbour?).
    """
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.size(0)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    # Positive for sample i is i+n (and vice versa)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    loss = F.cross_entropy(sim, targets)
    acc = (sim.argmax(dim=1) == targets).float().mean()
    return loss, acc
