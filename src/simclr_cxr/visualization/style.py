"""Shared chart styling. Colors are validated slots of the reference categorical palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANT_LABELS = {"scratch": "From scratch", "library": "simclr library"}
VARIANT_COLORS = {"scratch": "#2a78d6", "library": "#eb6834"}  # slots 1-2
CLASS_COLORS = ["#1baf7a", "#6250d6"]  # slots 3 & 7: normal, pneumonia (distinct from variants)
HEAT_COLOR = "#eda100"  # slot 4, single-hue ramp for Grad-CAM
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DPI = 160

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def bare(ax: Axes) -> None:
    """Strip ticks, grid and spines (for image panels)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig: Figure, path: str | Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
