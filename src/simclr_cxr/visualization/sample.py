"""Single-image walkthrough: input -> SimCLR views -> Grad-CAM -> predicted probabilities."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..config import Variant
from ..domain import CLASS_NAMES, FloatMap, GrayImage, Probabilities
from .style import (CLASS_COLORS, GRID, HEAT_COLOR, INK, INK_2, VARIANT_COLORS, VARIANT_LABELS,
                    bare, plt, save)

HEAT_CMAP = LinearSegmentedColormap.from_list("heat", [(1, 1, 1, 0), HEAT_COLOR])


class VariantExplanation(TypedDict):
    views: tuple[FloatMap, FloatMap]  # two SimCLR augmented views
    cam: FloatMap  # HxW in [0, 1]
    probs: Probabilities


def plot_sample_prediction(image: GrayImage, index: int, label: int,
                           per_variant: Mapping[Variant, VariantExplanation],
                           path: str | Path) -> None:
    """One row per variant: input | augmented view 1 | view 2 | Grad-CAM | P(class) bars.

    `per_variant[v]` = dict(views=(2 HxW arrays), cam=HxW in [0,1], probs=[P(normal), P(pneu)]).
    """
    image = np.asarray(image)
    n = len(per_variant)
    fig = plt.figure(figsize=(13, 2.9 * n + 0.6))
    gs = fig.add_gridspec(n, 5, width_ratios=[1, 1, 1, 1, 1.5], wspace=0.35, hspace=0.45)
    for row, (v, out) in enumerate(per_variant.items()):
        color = VARIANT_COLORS[v]
        panels = [(image, "Input X-ray"), (out["views"][0], "SimCLR view 1"),
                  (out["views"][1], "SimCLR view 2")]
        for col, (img, title) in enumerate(panels):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img, cmap="gray")
            ax.set_title(title, fontsize=9.5, loc="center", fontweight="normal", color=INK_2)
            bare(ax)
            if col == 0:
                ax.set_ylabel(VARIANT_LABELS[v], color=color, fontsize=11, fontweight="bold")
        ax = fig.add_subplot(gs[row, 3])
        ax.imshow(image, cmap="gray")
        hm = ax.imshow(out["cam"], cmap=HEAT_CMAP, vmin=0, vmax=1, alpha=0.85)
        ax.set_title("Grad-CAM (pneumonia)", fontsize=9.5, loc="center", fontweight="normal",
                     color=INK_2)
        bare(ax)
        cb = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 1])
        cb.ax.set_yticklabels(["low", "high"], fontsize=8, color=INK_2)
        cb.outline.set_visible(False)

        ax = fig.add_subplot(gs[row, 4])
        probs = np.asarray(out["probs"])
        pred = int(np.argmax(probs))
        bars = ax.barh([1, 0], probs, color=CLASS_COLORS, height=0.55)
        for b, p, name in zip(bars, probs, CLASS_NAMES):
            ax.text(min(p, 0.62) + 0.02, b.get_y() + b.get_height() / 2, f"{name}  {p:.1%}",
                    va="center", fontsize=9.5, color=INK, fontweight="bold" if p == np.max(probs)
                    else "normal")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.axvline(0.5, color=GRID, lw=1, ls="--")
        ax.grid(axis="y", visible=False)
        ok = "correct" if pred == label else "wrong"
        ax.set_title(f"Prediction: {CLASS_NAMES[pred]} ({ok})", fontsize=10, color=INK)
        ax.set_xlabel("Probability", fontsize=9)
    fig.suptitle(f"Test image #{index} (true label: {CLASS_NAMES[label]}) — what each model sees "
                 "and predicts", x=0.01, ha="left", fontweight="bold", fontsize=12)
    save(fig, path)
